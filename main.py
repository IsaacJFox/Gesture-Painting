"""Gesture Painting blackboard. Run: python main.py"""
import argparse
import math
import time
import tkinter as tk
import threading
from PIL import Image, ImageTk
from collections import deque
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from hand_tracking import HandTracking
from gestures import GestureRecognition, ClearHold, _thumb_index_frame
from movable import ObjectDrawing, PinchMove

WIDTH, HEIGHT = 1280, 720
TOP, BOTTOM = 85, 670
WINDOW = 'Gesture Painting'
COLORS = [('White', (255, 255, 255)), ('Green', (80, 255, 80)),
          ('Blue', (255, 170, 60)), ('Pink', (200, 80, 255))]

SMOOTHING_LEVELS = [
    (3.0, 0.010, 0.0),
    (2.0, 0.008, 0.0),
    (1.5, 0.006, 0.0),
    (1.0, 0.005, 0.0),
    (0.8, 0.004, 0.0),
    (0.6, 0.004, 2.0),
    (0.5, 0.003, 3.0),
    (0.4, 0.003, 4.0),
    (0.3, 0.002, 5.0),
]
DEFAULT_SMOOTHING = 0


class TextBox:
    HANDLE = 18
    MIN_W = 90
    MIN_H = 50
    PADDING = 8

    def __init__(self, x, y, w, h, color=(255, 255, 255), text=''):
        self.x = int(x)
        self.y = int(y)
        self.w = int(w)
        self.h = int(h)
        self.color = tuple(int(c) for c in color)
        self.text = text
        self.editing = False

    @property
    def rect(self):
        return self.x, self.y, self.w, self.h

    def clamp(self):
        self.w = min(WIDTH - 1, max(self.MIN_W, self.w))
        self.h = min(BOTTOM - TOP, max(self.MIN_H, self.h))
        self.x = max(0, min(WIDTH - 1 - self.w, self.x))
        self.y = max(TOP, min(BOTTOM - self.h, self.y))

    def contains(self, x, y):
        return self.x <= x <= self.x + self.w and self.y <= y <= self.y + self.h

    def handle_at(self, x, y):
        handles = {
            'nw': (self.x, self.y),
            'ne': (self.x + self.w, self.y),
            'sw': (self.x, self.y + self.h),
            'se': (self.x + self.w, self.y + self.h),
        }
        for name, (hx, hy) in handles.items():
            if abs(x - hx) <= self.HANDLE and abs(y - hy) <= self.HANDLE:
                return name
        return None

    def move_by(self, dx, dy):
        self.x += int(dx)
        self.y += int(dy)
        self.clamp()

    def resize_from(self, handle, x, y):
        left, top = self.x, self.y
        right, bottom = self.x + self.w, self.y + self.h
        if 'n' in handle:
            top = max(TOP, min(bottom - self.MIN_H, y))
        if 's' in handle:
            bottom = min(BOTTOM, max(top + self.MIN_H, y))
        if 'w' in handle:
            left = max(0, min(right - self.MIN_W, x))
        if 'e' in handle:
            right = min(WIDTH-1, max(left + self.MIN_W, x))
        self.x, self.y = left, top
        self.w, self.h = right - left, bottom - top
        self.clamp()

    def _wrap_lines(self, blink=False):
        text = self.text + ('|' if blink else '')
        if not text:
            return []
        lines, current = [], ''
        max_width = max(20, self.w - 2 * self.PADDING)
        for ch in text:
            if ch == '\n':
                lines.append(current)
                current = ''
                continue
            trial = current + ch
            width = cv2.getTextSize(trial, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)[0][0]
            if width <= max_width or not current:
                current = trial
            else:
                lines.append(current)
                current = ch
        if current or text.endswith('\n'):
            lines.append(current)
        return lines

    def draw(self, image, active=False, blink=False, controls=True):
        border = (0, 220, 255) if active else self.color
        thickness = 2 if active else 1
        cv2.rectangle(image, (self.x, self.y), (self.x + self.w, self.y + self.h), border, thickness)
        if controls:
            for px, py in ((self.x, self.y), (self.x + self.w, self.y), (self.x, self.y + self.h), (self.x + self.w, self.y + self.h)):
                cv2.rectangle(image, (px - 8, py - 8), (px + 8, py + 8), (240, 240, 240), -1)
                cv2.rectangle(image, (px - 8, py - 8), (px + 8, py + 8), (20, 20, 20), 1)
            title = 'TEXT' + (' (typing)' if self.editing else '')
            cv2.putText(image, title, (self.x + 8, self.y - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.45, border, 1)
        lines = self._wrap_lines(blink and self.editing)
        if not lines and active and not self.editing and controls:
            cv2.putText(image, 'Click inside to type', (self.x + 8, self.y + 28),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (160, 160, 160), 1)
            return
        line_height = 22
        y = self.y + self.PADDING + 14
        for line in lines:
            if y > self.y + self.h - self.PADDING:
                break
            cv2.putText(image, line, (self.x + self.PADDING, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, self.color, 1, cv2.LINE_AA)
            y += line_height


def wobble(points):
    pts = list(points)[-30:]
    if len(pts) < 3:
        return 0.0
    total = 0.0
    for a, b, c in zip(pts, pts[1:], pts[2:]):
        total += math.hypot(a[0] - 2 * b[0] + c[0], a[1] - 2 * b[1] + c[1])
    return total / (len(pts) - 2)


def draw_trail(display, trail, color, thickness):
    pts = [(int(x), int(y)) for x, y in trail]
    for a, b in zip(pts, pts[1:]):
        cv2.line(display, a, b, color, thickness, cv2.LINE_AA)


class GesturePainting:
    def __init__(self, camera_index=1):
        self.camera_index = camera_index
        self.board = ObjectDrawing(WIDTH, HEIGHT)
        self.pinch = PinchMove(WIDTH, HEIGHT, TOP, BOTTOM)
        self.recognizer = GestureRecognition(history_size=5, aspect=WIDTH / HEIGHT)
        self.clear_hold = ClearHold()
        self.camera = None
        self.tracker = None
        self.webcam_background = False
        self.blur_on = True
        self.segmenter = None
        self.message = ''
        self.message_until = 0
        self.color_index = 0
        self.hover_target = None
        self.hover_since = 0
        self.hover_fired = False
        self.fps = 0.0
        self.last_frame = time.monotonic()
        self.debug = False
        self.raw_trail = deque(maxlen=90)
        self.pen_trail = deque(maxlen=90)
        self.times = [0.0, 0.0, 0.0]
        self.smoothing = DEFAULT_SMOOTHING
        self.cursor_position = None
        self.textboxes = []
        self.active_textbox = None
        self.drag_mode = None
        self.drag_start = None
        self.last_display = None
        self.root = None
        self.editor = None
        self.editor_item = None
        self.scale = 1.0
        self.latest = None
        self.frame_lock = threading.Lock()
        self.stop_event = threading.Event()
        self.camera_error = None
        self.apply_smoothing()

    def apply_smoothing(self):
        min_cutoff, beta, string = SMOOTHING_LEVELS[self.smoothing]
        self.board.direct_tracking = self.smoothing == 0
        self.board.MIN_CUTOFF = min_cutoff
        self.board.BETA = beta
        self.board.STRING_LENGTH = string

    def notify(self, message):
        self.message, self.message_until = message, time.monotonic() + 3

    def start_webcam(self):
        self.camera = cv2.VideoCapture(self.camera_index)
        if not self.camera.isOpened():
            raise RuntimeError('Cannot open webcam. Allow camera access or try --camera 1.')
        self.camera.set(cv2.CAP_PROP_FRAME_WIDTH, WIDTH)
        self.camera.set(cv2.CAP_PROP_FRAME_HEIGHT, HEIGHT)
        self.camera.set(cv2.CAP_PROP_FPS, 30)
        self.camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self.tracker = HandTracking(max_hands=2, detection_confidence=.7, tracking_confidence=.6)
        import mediapipe as mp
        self.segmenter = mp.solutions.selfie_segmentation.SelfieSegmentation(model_selection=1)

    def set_active_textbox(self, box):
        if self.active_textbox and self.active_textbox is not box:
            self.active_textbox.editing = False
        self.active_textbox = box

    def text_editing(self):
        return self.active_textbox is not None and self.active_textbox.editing

    def select_color(self, point, mode, now):
        x, y = point
        target = (x - 650) // 130 if 650 <= x < 1170 and 10 <= y <= 65 and mode == 'draw' else None
        if target != self.hover_target:
            self.hover_target, self.hover_since, self.hover_fired = target, now, False
        if target is not None and now - self.hover_since >= 0.7 and not self.hover_fired:
            self.color_index = int(target)
            self.board.color = COLORS[self.color_index][1]
            self.hover_fired = True
        return target

    def create_textbox_from_rect(self, rect):
        left, top, right, bottom = rect
        x1 = int(left * WIDTH) - 18
        y1 = int(top * HEIGHT) - 18
        x2 = int(right * WIDTH) + 18
        y2 = int(bottom * HEIGHT) + 18
        x1 = max(0, min(WIDTH - TextBox.MIN_W, x1))
        y1 = max(TOP, min(BOTTOM - TextBox.MIN_H, y1))
        x2 = max(x1 + TextBox.MIN_W, min(WIDTH, x2))
        y2 = max(y1 + TextBox.MIN_H, min(BOTTOM, y2))
        box = TextBox(x1, y1, x2 - x1, y2 - y1, COLORS[self.color_index][1])
        box.clamp()
        self.textboxes.append(box)
        self.set_active_textbox(box)
        self.notify('Text box created - drag corners to resize, click to type')

    def draw_textboxes(self, display, now):
        blink = int(now * 2) % 2 == 0
        for box in self.textboxes:
            box.draw(display, active=(box is self.active_textbox), blink=blink)

    def save_snapshot(self, display):
        folder = Path(__file__).resolve().parent / 'saved_drawings'
        folder.mkdir(exist_ok=True)
        path = folder / (datetime.now().strftime('drawing_%Y%m%d_%H%M%S_%f') + '.png')
        if not cv2.imwrite(str(path), display):
            raise OSError('Could not save drawing')
        return path

    def handle_textbox_key(self, key):
        box = self.active_textbox
        if box is None or not box.editing:
            return False
        if key in (13, 10):
            box.editing = False
            self.notify('Text saved')
            return True
        if key in (8, 127):
            box.text = box.text[:-1]
            return True
        if key == 27:
            box.editing = False
            return True
        if key == 9:
            box.text += '    '
            return True
        if key in (ord('q'), ord('Q')):
            # Let q type while editing.
            box.text += chr(key)
            return True
        if 32 <= key <= 126:
            box.text += chr(key)
            return True
        return False

    def on_mouse(self, event, x, y, flags, param):
        # A click edits; a drag moves; a corner drag resizes.
        if event == cv2.EVENT_LBUTTONDBLCLK:
            for box in reversed(self.textboxes):
                if box.contains(x, y) and not box.handle_at(x, y):
                    self.set_active_textbox(box)
                    box.editing = True
                    self.drag_mode = None
                    self.drag_start = None
                    return
        elif event == cv2.EVENT_LBUTTONDOWN:
            self.drag_mode = None
            self.drag_start = (x, y)
            self.drag_moved = False
            for box in reversed(self.textboxes):
                handle = box.handle_at(x, y)
                if handle or box.contains(x, y):
                    self.set_active_textbox(box)
                    self.board.stop()
                    self.drag_mode = ('resize', handle) if handle else ('move', x-box.x, y-box.y)
                    return
            self.set_active_textbox(None)
        elif event in (cv2.EVENT_MOUSEMOVE, cv2.EVENT_LBUTTONUP):
            box = self.active_textbox
            if box is not None and self.drag_mode and self.drag_start:
                moved = math.hypot(x-self.drag_start[0], y-self.drag_start[1]) >= 4
                kind = self.drag_mode[0]
                self.drag_moved = self.drag_moved or moved
                if self.drag_moved:
                    box.editing = False
                    if kind == 'resize':
                        box.resize_from(self.drag_mode[1], max(0,min(WIDTH-1,x)), max(TOP,min(BOTTOM,y)))
                    else:
                        box.x = x-self.drag_mode[1]
                        box.y = y-self.drag_mode[2]
                        box.clamp()
                elif event == cv2.EVENT_LBUTTONUP and kind == 'move':
                    box.editing = True
                    self.notify('Typing - Enter to finish')
            if event == cv2.EVENT_LBUTTONUP:
                self.drag_mode = None
                self.drag_start = None

    def camera_worker(self):
        try:
            self.start_webcam()
            while not self.stop_event.is_set():
                t0 = time.perf_counter()
                ok, frame = self.camera.read()
                if not ok:
                    self.camera_error = 'Camera frame unavailable - check iPhone connection'
                    if self.stop_event.wait(.15):
                        break
                    continue
                frame = cv2.flip(frame, 1)
                t1 = time.perf_counter()
                hands = self.tracker.detectHand(frame)
                if self.blur_on:
                    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    mask = self.segmenter.process(rgb).segmentation_mask
                    if mask is not None:
                        blurred = cv2.GaussianBlur(frame, (55, 55), 0)
                        frame = np.where((mask > .6)[:, :, None], frame, blurred)
                frame = cv2.resize(frame, (WIDTH, HEIGHT))
                t2 = time.perf_counter()
                with self.frame_lock:
                    self.latest = (frame, hands, t0, t1, t2)
                    self.camera_error = None
        except Exception as exc:
            self.camera_error = str(exc)
        finally:
            if self.segmenter is not None:
                self.segmenter.close()
            if self.tracker is not None:
                self.tracker.close()
            if self.camera is not None:
                self.camera.release()

    def build_ui(self):
        self.root = tk.Tk()
        self.root.title(WINDOW)
        self.scale = min(1.0, (self.root.winfo_screenwidth()-40)/WIDTH,
                         (self.root.winfo_screenheight()-100)/HEIGHT)
        self.view_width = int(WIDTH*self.scale)
        self.view_height = int(HEIGHT*self.scale)
        self.canvas = tk.Canvas(self.root, width=self.view_width, height=self.view_height,
                                highlightthickness=0, bg='black')
        self.canvas.pack()
        self.root.resizable(False, False)
        self.image_item = self.canvas.create_image(0, 0, anchor='nw')
        self.canvas.bind('<ButtonPress-1>', self.mouse_down)
        self.canvas.bind('<B1-Motion>', self.mouse_drag)
        self.canvas.bind('<ButtonRelease-1>', self.mouse_up)
        self.canvas.bind('<Double-Button-1>', self.mouse_down)
        self.canvas.bind('<KeyPress>', self.native_key)
        self.root.protocol('WM_DELETE_WINDOW', self.close_program)
        self.canvas.focus_set()
        self.clean_display = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
        self.background = None
        self.show_display()

    def show_display(self):
        display = self.clean_display.copy()
        self.draw_textboxes(display, time.monotonic())
        self.pinch.draw(display)
        rgb = cv2.cvtColor(display, cv2.COLOR_BGR2RGB)
        if self.scale != 1.0:
            rgb = cv2.resize(rgb, (self.view_width, self.view_height))
        self.photo = ImageTk.PhotoImage(Image.fromarray(rgb), master=self.root)
        self.canvas.itemconfigure(self.image_item, image=self.photo)

    def mouse_point(self, event):
        return round(event.x/self.scale), round(event.y/self.scale)

    def mouse_down(self, event):
        self.pinch.reset()
        self.finish_edit()
        self.canvas.focus_set()
        x, y = self.mouse_point(event)
        self.on_mouse(cv2.EVENT_LBUTTONDOWN, x, y, 0, None)
        self.show_display()
        return 'break'

    def mouse_drag(self, event):
        x, y = self.mouse_point(event)
        self.on_mouse(cv2.EVENT_MOUSEMOVE, x, y, 0, None)
        self.show_display()
        return 'break'

    def mouse_up(self, event):
        x, y = self.mouse_point(event)
        self.on_mouse(cv2.EVENT_LBUTTONUP, x, y, 0, None)
        if self.text_editing():
            self.begin_edit()
        self.show_display()
        return 'break'

    def begin_edit(self):
        box = self.active_textbox
        if box is None or self.editor is not None:
            return
        box.editing = True
        b,g,r = box.color
        color = f'#{r:02x}{g:02x}{b:02x}'
        self.editor = tk.Text(self.canvas, wrap='word', bg='#101010', fg=color,
                              insertbackground=color, relief='flat', borderwidth=0,
                              highlightthickness=0, font=('Helvetica', 15), undo=True)
        self.editor.insert('1.0', box.text)
        self.editor.mark_set('insert', 'end-1c')
        self.editor_item = self.canvas.create_window(
            round((box.x+12)*self.scale), round((box.y+12)*self.scale),
            width=max(20, round((box.w-24)*self.scale)),
            height=max(20, round((box.h-24)*self.scale)), anchor='nw', window=self.editor)
        self.editor.bind('<Return>', self.finish_edit_event)
        self.editor.bind('<Escape>', self.finish_edit_event)
        self.editor.bind('<FocusOut>', self.finish_edit_event)
        self.editor.focus_set()
        self.root.after_idle(lambda: self.editor.focus_force() if self.editor else None)

    def finish_edit_event(self, event=None):
        self.finish_edit()
        return 'break'

    def finish_edit(self):
        if self.editor is not None:
            editor, self.editor = self.editor, None
            if self.active_textbox is not None:
                self.active_textbox.text = editor.get('1.0', 'end-1c')
                self.active_textbox.editing = False
            self.canvas.delete(self.editor_item)
            editor.destroy()
            self.editor_item = None
            self.canvas.focus_set()
        elif self.active_textbox is not None:
            self.active_textbox.editing = False

    def run(self, demo=False):
        self.build_ui()
        if demo:
            self.create_textbox_from_rect((.25,.30,.60,.55))
            for point in [(180,350),(220,390),(260,350)]:
                self.board.stroke(point,'draw')
            self.board.stop()
            self.clean_display = self.board.render()
            self.show_display()
        else:
            self.worker = threading.Thread(target=self.camera_worker, daemon=True)
            self.worker.start()
            self.root.after(1, self.tick)
        self.root.mainloop()

    def tick(self):
        if self.stop_event.is_set():
            return
        with self.frame_lock:
            packet, self.latest = self.latest, None
        if packet is None:
            if self.pinch.last is not None and time.monotonic()-self.pinch.last > .4:
                self.pinch.reset()
                self.show_display()
            if self.camera_error:
                self.board.stop()
                self.clear_hold.update(False)
                self.clean_display = self.board.render(self.background)
                cv2.putText(self.clean_display, self.camera_error[:100], (15, 35), 0, .65, (0,220,255), 2)
                self.show_display()
            self.root.after(15, self.tick)
            return
        frame, hands, t0, t1, t2 = packet
        now = time.monotonic()
        mode = self.recognizer.recognizeGestures(hands, now)
        if self.pinch.update(hands, now, self.board, self.textboxes,
                             enabled=not self.text_editing() and self.drag_mode is None
                             and mode not in ('color', 'clear', 'textbox')):
            self.board.stop()
            mode = 'move'
            if self.pinch.grabbed and self.pinch.target in self.textboxes:
                self.set_active_textbox(self.pinch.target)
        choice = self.recognizer.color_choice if not self.text_editing() and self.drag_mode is None else None
        if choice is not None:
            self.board.stop()
            self.color_index = choice
            self.board.color = COLORS[choice][1]
            if self.active_textbox is not None:
                self.active_textbox.color = COLORS[choice][1]
            self.notify('Color selected: ' + COLORS[choice][0])
        if self.recognizer.textbox_request is not None and not self.text_editing() and self.drag_mode is None:
            self.board.stop()
            self.create_textbox_from_rect(self.recognizer.textbox_request)
        self.fps = 0.9 * self.fps + 0.1 / max(now - self.last_frame, 1e-6)
        self.last_frame = now
        clear, progress = self.clear_hold.update(mode == 'clear' and not self.text_editing() and self.drag_mode is None, now)
        if clear:
            self.pinch.reset()
            self.board.clearCanvas()
            self.textboxes.clear()
            self.active_textbox = None
            self.notify('Board cleared - lower hands to continue')

        primary = self.recognizer.primary
        point = None
        if hands and primary is not None:
            p = primary.landmark
            if mode == 'erase':
                x = sum(p[i].x for i in (0, 5, 9, 13, 17)) / 5
                y = sum(p[i].y for i in (0, 5, 9, 13, 17)) / 5
            else:
                x, y = p[8].x, p[8].y
            point = (max(0, min(WIDTH - 1, int(x * WIDTH))),
                     max(0, min(HEIGHT - 1, int(y * HEIGHT))))
            self.select_color((int(point[0]), int(point[1])), mode, now)
        else:
            self.hover_target = None

        draw_allowed = not self.text_editing() and self.drag_mode is None
        if point and TOP <= point[1] < BOTTOM and mode in ('draw', 'highlight', 'erase') and draw_allowed:
            self.board.stroke(point, mode)
            if mode in ('draw', 'highlight') and self.board.previous:
                self.raw_trail.append(point)
                self.pen_trail.append(self.board.previous)
        else:
            self.board.stop()
            self.raw_trail.clear()
            self.pen_trail.clear()

        background = frame if self.webcam_background else None
        self.background = background
        display = self.board.render(background)
        cv2.rectangle(display, (0, 0), (WIDTH, TOP), (32, 32, 32), -1)
        cv2.rectangle(display, (0, BOTTOM), (WIDTH, HEIGHT), (32, 32, 32), -1)
        shapes = 'ON' if self.board.auto_shapes else 'OFF'
        label = f'Gesture Painting | {mode.upper()} | Auto-shapes: {shapes} | {self.fps:.0f} fps'
        cv2.putText(display, label, (15, 30), 0, 0.7, (255, 255, 255), 2)
        cv2.putText(display, f'Brush: {self.board.brush_size} | {COLORS[self.color_index][0]} | Smoothing {self.smoothing}/{len(SMOOTHING_LEVELS) - 1}',
                    (15, 60), 0, 0.5, (200, 200, 200), 1)
        for i, (name, color) in enumerate(COLORS):
            left = 650 + i * 130
            cv2.rectangle(display, (left, 10), (left + 120, 65), color, 2 if i != self.color_index else 4)
            cv2.putText(display, f'{i + 1}: {name}', (left + 10, 43), 0, 0.55, color, 1)

        preview = cv2.resize(frame, (240, 135))
        display[TOP:TOP + 135, WIDTH - 240:WIDTH] = preview
        l_count = sum(_thumb_index_frame(h, WIDTH / HEIGHT) for h in hands)
        cv2.putText(display, f'Hands: {len(hands)} | L poses: {l_count}/2',
                    (WIDTH-238, TOP+152), 0, .48, (0,220,255), 1)

        if point:
            if self.board.previous is not None:
                self.cursor_position = self.board.previous
            elif self.board.direct_tracking or self.cursor_position is None:
                self.cursor_position = point
            else:
                alpha = 0.30
                self.cursor_position = (
                    self.cursor_position[0] + alpha * (point[0] - self.cursor_position[0]),
                    self.cursor_position[1] + alpha * (point[1] - self.cursor_position[1]),
                )
            cursor = (int(round(self.cursor_position[0])), int(round(self.cursor_position[1])))
            cv2.circle(display, cursor, 50 if mode == 'erase' else 9, (160, 160, 160), 2)
        else:
            self.cursor_position = None


        if self.debug:
            draw_trail(display, self.raw_trail, (60, 60, 255), 1)
            draw_trail(display, self.pen_trail, (80, 255, 80), 2)
            cam_ms, track_ms, draw_ms = self.times
            cv2.putText(display, f'cam wait {cam_ms:.0f} ms | tracking {track_ms:.0f} ms | draw {draw_ms:.0f} ms',
                        (15, 110), 0, 0.55, (0, 200, 255), 1)
            cv2.putText(display, f'wobble raw {wobble(self.raw_trail):.1f} px | pen {wobble(self.pen_trail):.1f} px | glitches dropped {self.board.spikes}',
                        (15, 135), 0, 0.55, (0, 200, 255), 1)

        if mode == 'color':
            state = self.recognizer.color_state
            if state == 'idle':
                hint = 'Hold thumbs up to select color'
            elif state == 'release_thumb':
                hint = 'Lower thumb, then show 1-4 fingers'
            elif state == 'choose':
                count = self.recognizer.color_count
                hint = ('Hold 1-4 fingers' if count is None else
                        f'{count}: {COLORS[count - 1][0]} - hold to select')
            else:
                hint = 'Lower all fingers to return to drawing'
            cv2.putText(display, hint, (20, 165), 0, .65, (0, 220, 255), 2)
            cv2.rectangle(display, (20, 175),
                          (20 + int(360 * self.recognizer.color_progress), 181),
                          (0, 220, 255), -1)
        elif mode == 'textbox':
            hint = 'Make a 2-hand square frame to create a text box'
            cv2.putText(display, hint, (20, 165), 0, .65, (0, 220, 255), 2)
            cv2.rectangle(display, (20, 175),
                          (20 + int(360 * self.recognizer.textbox_progress), 181),
                          (0, 220, 255), -1)
        if mode == 'clear':
            cv2.putText(display, f'Hold BOTH palms to clear: {progress:.0%}',
                        (300, 120), 0, 0.7, (0, 220, 255), 2)
            cv2.rectangle(display, (300, 130), (300 + int(500 * progress), 140), (0, 220, 255), -1)

        if self.active_textbox is not None:
            cv2.putText(display, 'Text box: drag corners to resize | click to type | Del: remove | Pinch to move objects',
                        (15, 664), 0, 0.48, (230, 230, 230), 1)
        else:
            cv2.putText(display, '2 fingers: draw | 3: highlight | Palm: erase | Both palms: clear | Thumb up: color | Frame: text | Pinch: move',
                        (15, 692), 0, 0.50, (230, 230, 230), 1)
        cv2.putText(display, 'B: camera | S: save | 1-4: color | +/-: brush | [ ]: smooth | T: shapes | M: blur | D: debug | Q: quit',
                    (15, 713), 0, 0.48, (180, 180, 180), 1)
        if now < self.message_until:
            cv2.putText(display, self.message, (20, 640), 0, 0.65, (0, 220, 255), 2)

        self.clean_display = display
        self.show_display()
        t3 = time.perf_counter()
        sample = ((t1-t0)*1000, (t2-t1)*1000, (t3-t2)*1000)
        self.times = [0.9*old+0.1*new for old,new in zip(self.times,sample)]
        self.root.after(1, self.tick)

    def native_key(self, event):
        if event.keysym in ('BackSpace', 'Delete'):
            self.pinch.reset()
            if self.active_textbox is not None:
                self.textboxes.remove(self.active_textbox)
                self.active_textbox = None
                self.show_display()
            return 'break'
        key = ord(event.char.lower()) if len(event.char) == 1 else -1
        if key in (ord('q'), 27):
            self.close_program()
            return 'break'
        if key == ord('d'):
            self.debug = not self.debug
        elif key == ord('t'):
            self.board.stop()
            self.board.auto_shapes = not self.board.auto_shapes
            self.notify('Auto-shapes ' + ('ON' if self.board.auto_shapes else 'OFF'))
        elif key in (ord('['), ord(']')):
            step = -1 if key == ord('[') else 1
            self.smoothing = max(0, min(len(SMOOTHING_LEVELS) - 1, self.smoothing + step))
            self.board.stop()
            self.apply_smoothing()
            self.notify(f'Smoothing {self.smoothing}/{len(SMOOTHING_LEVELS) - 1}')
        elif key == ord('m'):
            self.blur_on = not self.blur_on
            self.notify('Background blur ' + ('ON' if self.blur_on else 'OFF'))
        elif key == ord('b'):
            self.webcam_background = not self.webcam_background
            self.board.stop()
        elif key == ord('s'):
            image = self.board.render(self.background)
            for box in self.textboxes:
                box.draw(image, active=False, blink=False, controls=False)
            path = self.save_snapshot(image)
            self.notify('Saved: ' + path.name)
        elif key in map(ord, '1234'):
            self.color_index = key - ord('1')
            self.board.color = COLORS[self.color_index][1]
            if self.active_textbox is not None:
                self.active_textbox.color = COLORS[self.color_index][1]
            self.board.stop()
        elif key in (ord('+'), ord('='), ord('-')):
            self.board.brush_size = max(2, min(25, self.board.brush_size + (-1 if key == ord('-') else 1)))
        self.show_display()
        return 'break'

    def close_program(self):
        self.stop_event.set()
        if self.root is not None:
            self.root.destroy()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--camera', type=int, default=0)
    parser.add_argument('--demo', action='store_true', help='Test mouse and text without a webcam')
    args = parser.parse_args()
    GesturePainting(args.camera).run(demo=args.demo)
