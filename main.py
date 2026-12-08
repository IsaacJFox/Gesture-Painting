"""Gesture Painting blackboard. Run: python main.py"""
import argparse
import math
import time
import tkinter as tk
from tkinter import filedialog, messagebox
from contextlib import contextmanager
import threading
from PIL import Image, ImageTk, ImageOps
from collections import deque
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

from hand_tracking import HandTracking
from gestures import GestureRecognition, ClearHold, _thumb_index_frame
from movable import ObjectDrawing, PinchMove
from voice_commands import VoiceListener, ToolControl, parse_command
# Canvas size, drawing boundaries, and available pen colors.
WIDTH, HEIGHT = 1280, 720
TOP, BOTTOM = 85, 670
WINDOW = 'Gesture Painting'
COLORS = [('White', (255, 255, 255)), ('Green', (80, 255, 80)),
          ('Blue', (255, 170, 60)), ('Pink', (200, 80, 255))]

# Settings for the different smoothing levels.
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

# Handles PDF and image backgrounds for the canvas.
class DocumentCanvas:
    """Immutable PDF/image background, independent of the annotation layers."""

    # Load a PDF or image without changing the original file.
    def __init__(self, path):
        self.path = Path(path)
        self.pdf = None
        self.image = None
        # Check whether the selected file is a PDF or an image.
        if self.path.suffix.lower() == '.pdf':
            try:
                import pypdfium2 as pdfium
            except ImportError as exc:
                raise RuntimeError("PDF support is missing. Run: python -m pip install pypdfium2") from exc
            self.pdf = pdfium.PdfDocument(str(self.path))
            self.count = len(self.pdf)
            if not self.count:
                self.close()
                raise ValueError('The PDF contains no pages.')
        else:
            with Image.open(self.path) as original:
                image = ImageOps.exif_transpose(original).convert('RGBA')
                white = Image.new('RGBA', image.size, 'white')
                white.alpha_composite(image)
                self.image = white.convert('RGB')
            self.count = 1

    # Resize and center the selected page on the canvas.
    def background(self, index):
        if not 0 <= index < self.count:
            raise IndexError('Page out of range')
        max_w, max_h = WIDTH - 24, BOTTOM - TOP - 16
        if self.pdf is not None:
            page = self.pdf[index]
            try:
                w, h = page.get_size()
                bitmap = page.render(scale=min(max_w / w, max_h / h) * 2)
                try:
                    image = bitmap.to_pil().convert('RGB')
                finally:
                    bitmap.close()
            finally:
                page.close()
        else:
            image = self.image.copy()
        # Fit the image inside the drawing area.
        scale = min(max_w / image.width, max_h / image.height)
        image = image.resize((max(1, min(max_w, round(image.width * scale))),
                              max(1, min(max_h, round(image.height * scale)))),
                             Image.Resampling.LANCZOS)
        frame = np.full((HEIGHT, WIDTH, 3), 55, dtype=np.uint8)
        x = (WIDTH - image.width) // 2
        y = TOP + (BOTTOM - TOP - image.height) // 2
        frame[y:y+image.height, x:x+image.width] = cv2.cvtColor(
            np.asarray(image), cv2.COLOR_RGB2BGR)
        return frame

    # Close the PDF when it is no longer needed.
    def close(self):
        if self.pdf is not None:
            self.pdf.close()
            self.pdf = None


# Handles text boxes, including moving, resizing, and displaying text.
class TextBox:
    HANDLE = 18
    MIN_W = 90
    MIN_H = 50
    PADDING = 8

    # Set the starting position, size, color, and text.
    def __init__(self, x, y, w, h, color=(255, 255, 255), text=''):
        self.x = int(x)
        self.y = int(y)
        self.w = int(w)
        self.h = int(h)
        self.color = tuple(int(c) for c in color)
        self.text = text
        self.editing = False

    # Return the position and size of the text box.
    @property
    def rect(self):
        return self.x, self.y, self.w, self.h
    # Keep the text box inside the drawing area.
    def clamp(self):
        self.w = min(WIDTH - 1, max(self.MIN_W, self.w))
        self.h = min(BOTTOM - TOP, max(self.MIN_H, self.h))
        self.x = max(0, min(WIDTH - 1 - self.w, self.x))
        self.y = max(TOP, min(BOTTOM - self.h, self.y))

    # Check if a point is inside the text box.
    def contains(self, x, y):
        return self.x <= x <= self.x + self.w and self.y <= y <= self.y + self.h
    # Check if the mouse is near a resize corner.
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
    # Move the text box by the given distance.
    def move_by(self, dx, dy):
        self.x += int(dx)
        self.y += int(dy)
        self.clamp()
    # Resize the text box using the selected corner.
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
    # Wrap the text so it fits inside the box.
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
    # Draw the text box, its text, and any editing controls.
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

# Measures how shaky the recent drawing points are.
def wobble(points):
    pts = list(points)[-30:]
    if len(pts) < 3:
        return 0.0
    total = 0.0
    for a, b, c in zip(pts, pts[1:], pts[2:]):
        total += math.hypot(a[0] - 2 * b[0] + c[0], a[1] - 2 * b[1] + c[1])
    return total / (len(pts) - 2)


# Draws the tracking trail for debugging.
def draw_trail(display, trail, color, thickness):
    pts = [(int(x), int(y)) for x, y in trail]
    for a, b in zip(pts, pts[1:]):
        cv2.line(display, a, b, color, thickness, cv2.LINE_AA)

# Connects the webcam, gestures, drawing tools, and user interface.
class GesturePainting:
    # Set up the starting settings for the painting app.
    def __init__(self, camera_index=1, voice=False, microphone_index=None, language='en-US'):
        self.camera_index = camera_index
        # Set up the drawing board and gesture tools.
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
        # Store recent tracking points for the debug view.
        self.raw_trail = deque(maxlen=90)
        self.pen_trail = deque(maxlen=90)
        self.times = [0.0, 0.0, 0.0]
        self.smoothing = DEFAULT_SMOOTHING
        self.cursor_position = None
        # Keep track of text boxes and mouse editing.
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
        # Share camera frames safely between threads.
        self.frame_lock = threading.Lock()
        self.stop_event = threading.Event()
        self.camera_error = None
        # Set up optional voice commands.
        self.control = ToolControl()
        self.voice = VoiceListener(microphone_index, language)
        self.voice_at_start = voice
        self.voice_status = 'OFF - V to enable (Whisper)'
        self.voice_notice = ''
        self.last_heard = ''
        self.voice_label = None
        # Keep track of the current document and its pages.
        self.document = None
        self.document_page = 0
        self.document_background = None
        self.document_pages = {}
        self.whiteboard_state = None
        self.document_busy = False
        self.document_voice_cutoff = 0.0
        self.document_label = None
        # Zoom changes the view, never the underlying page or annotation coordinates.
        self.zoom = 1.0
        self.view_x = 0.0
        self.view_y = float(TOP)
        self.pan_mode = False
        self.pan_start = None
        self.status_mode = 'pause'
        self.status_progress = 0.0
        self.apply_smoothing()
    # Apply the selected smoothing level to the drawing board.
    def apply_smoothing(self):
        min_cutoff, beta, string = SMOOTHING_LEVELS[self.smoothing]
        self.board.direct_tracking = self.smoothing == 0
        self.board.MIN_CUTOFF = min_cutoff
        self.board.BETA = beta
        self.board.STRING_LENGTH = string

    # Show a message for three seconds.
    def notify(self, message):
        self.message, self.message_until = message, time.monotonic() + 3
    # Finish the current stroke and clear its tracking trails.
    def reset_voice_stroke(self):
        self.board.stop()
        self.raw_trail.clear()
        self.pen_trail.clear()

    # Turn voice commands on or off.
    def toggle_voice(self):
        if self.voice.enabled:
            self.voice.stop()
            self.control.cancel()
            self.control.tool = None
            self.reset_voice_stroke()
            self.voice_status = 'OFF - V to enable'
            self.voice_notice = ''
            self.last_heard = ''
        elif self.voice.start():
            self.voice_status = 'Starting microphone (Whisper)'
            self.voice_notice = ''
            self.last_heard = ''
        else:
            self.voice_status = 'Microphone stopping - try V again'
        self.update_voice_status()

    # Update the voice status and clear confirmation message.
    def update_voice_status(self):
        tool = self.control.tool or 'gestures'
        line = f'Voice: {self.voice_status} | Tool: {tool} | V: voice | G: gestures'
        if self.control.pending_clear:
            left = max(0, self.control.clear_deadline - time.monotonic())
            detail = f'Say "confirm clear" or "cancel" ({left:.0f}s) | Esc cancels'
        else:
            detail = 'Heard: ' + (self.last_heard or '-')[:90]
            if self.voice_notice:
                detail += ' | ' + self.voice_notice[:90]
        if self.voice_label is not None:
            self.voice_label.configure(text=line + '\n' + detail)

    # Check for new voice commands and apply them to the app.
    def voice_tick(self):
        if self.stop_event.is_set():
            return
        if self.document_busy:
            self.voice.poll()  # Never apply speech captured during a file dialog.
            self.root.after(60, self.voice_tick)
            return
        now = time.monotonic()
        if self.control.expire(now):
            self.voice_notice = 'Clear cancelled: timed out'
            self.notify(self.voice_notice)
        # Process microphone updates and recognized speech.
        for event in self.voice.poll():
            if event.kind == 'status':
                if self.voice.enabled:
                    self.voice_status = event.text
            elif event.kind == 'error':
                self.voice_status = 'ERROR - V to retry'
                self.control.cancel()
                self.control.tool = None
                self.voice_notice = event.text
                print(event.text)
                self.notify(event.text[:95])
            elif event.kind == 'notice':
                if self.voice.enabled:
                    self.voice_notice = event.text
            elif event.kind == 'text' and self.voice.enabled:
                now = time.monotonic()
                if event.captured_at < self.document_voice_cutoff:
                    continue
                # Ignore voice commands that are too old.
                if now - event.completed_at > 5 or now - event.captured_at > 15:
                    self.voice_notice = 'Voice response expired - repeat command'
                    continue
                self.last_heard = event.text
                command = parse_command(event.text)
                if command is None:
                    self.voice_notice = 'Command not recognized'
                    continue
                # Never interrupt text entry or a mouse drag with a voice command.
                if (self.text_editing() or self.drag_mode is not None
                        or self.pinch.grabbed):
                    self.voice_notice = 'Finish editing or dragging, then repeat'
                    continue
                self.reset_voice_stroke()
                self.pinch.reset()
                message, clear = self.control.apply(command, now, event.captured_at)
                # Apply the requested pen color.
                if command.action == 'color':
                    self.color_index = next(i for i, (name, _) in enumerate(COLORS)
                                            if name.lower() == command.value)
                    self.board.color = COLORS[self.color_index][1]
                    if self.active_textbox is not None:
                        self.active_textbox.color = self.board.color
                if self.control.pending_clear:
                    self.clear_hold.update(False, now)
                # Clear the board and text boxes after confirmation.
                if clear:
                    self.pinch.reset()
                    self.board.clearCanvas()
                    self.textboxes.clear()
                    self.active_textbox = None
                    self.hover_target = None
                    self.clean_display = self.board.render(self.background)
                    self.show_display()
                self.voice_notice = message
                self.notify(message)
        self.update_voice_status()
        self.root.after(60, self.voice_tick)

    # Open the webcam and set up hand tracking and background blur.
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
    # Select a text box and stop editing the previous one.
    def set_active_textbox(self, box):
        if self.active_textbox and self.active_textbox is not box:
            self.active_textbox.editing = False
        self.active_textbox = box

    # Check if the user is currently editing a text box.
    def text_editing(self):
        return self.active_textbox is not None and self.active_textbox.editing
    # Change the pen color when the user holds over a color box.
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
    # Create a text box from the two-hand frame gesture.
    def create_textbox_from_rect(self, rect):
        left, top, right, bottom = rect
        if self.document is not None:
            if bottom * HEIGHT <= TOP or top * HEIGHT >= BOTTOM:
                return
            x1b, y1b = self.screen_to_board(left * WIDTH, max(TOP, top * HEIGHT))
            x2b, y2b = self.screen_to_board(right * WIDTH, min(BOTTOM, bottom * HEIGHT))
            left, top, right, bottom = x1b/WIDTH, y1b/HEIGHT, x2b/WIDTH, y2b/HEIGHT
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
    # Draw all text boxes and update the blinking cursor.
    def draw_textboxes(self, display, now):
        blink = int(now * 2) % 2 == 0
        for box in self.textboxes:
            box.draw(display, active=(box is self.active_textbox), blink=blink)
    # Save the current drawing as a PNG file.
    def save_snapshot(self, display):
        folder = Path(__file__).resolve().parent / 'saved_drawings'
        folder.mkdir(exist_ok=True)
        path = folder / (datetime.now().strftime('drawing_%Y%m%d_%H%M%S_%f') + '.png')
        if not cv2.imwrite(str(path), display):
            raise OSError('Could not save drawing')
        return path
    # Handle typing and editing keys in a text box.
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
    # Handle clicking, moving, and resizing text boxes.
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
    # Read camera frames and track hands on a separate thread.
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
                # Mirror the camera so movement feels natural.
                frame = cv2.flip(frame, 1)
                t1 = time.perf_counter()
                hands = self.tracker.detectHand(frame)
                # Blur the background while keeping the person visible.
                if self.blur_on:
                    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    mask = self.segmenter.process(rgb).segmentation_mask
                    if mask is not None:
                        blurred = cv2.GaussianBlur(frame, (55, 55), 0)
                        frame = np.where((mask > .6)[:, :, None], frame, blurred)
                frame = cv2.resize(frame, (WIDTH, HEIGHT))
                t2 = time.perf_counter()
                # Pass the latest frame to the main interface.
                with self.frame_lock:
                    self.latest = (frame, hands, t0, t1, t2)
                    self.camera_error = None
        except Exception as exc:
            self.camera_error = str(exc)
        finally:
            # Release camera and tracking resources when finished.
            if self.segmenter is not None:
                self.segmenter.close()
            if self.tracker is not None:
                self.tracker.close()
            if self.camera is not None:
                self.camera.release()
    # Pause drawing and voice actions while working with files.
    @contextmanager
    def document_operation(self):
        """Pause UI drawing and discard voice commands during file operations."""
        self.document_busy = True
        self.pan_mode = False
        self.pan_start = None
        self.finish_edit()
        self.reset_voice_stroke()
        self.pinch.reset()
        self.control.cancel()
        self.clear_hold.update(False, time.monotonic())
        self.drag_mode = self.drag_start = None
        self.active_textbox = None
        self.hover_target = None
        try:
            yield
        finally:
            with self.frame_lock:
                self.latest = None
            self.voice.poll()
            self.document_voice_cutoff = time.monotonic()
            self.document_busy = False
            self.last_frame = time.monotonic()
            self.canvas.focus_set()
            self.update_document_toolbar()
            self.update_voice_status()

    # Update the document buttons and page information.
    def update_document_toolbar(self):
        if self.document_label is None:
            return
        active = self.document is not None
        label = (f'{self.document.path.name[:35]} | Page {self.document_page + 1}/{self.document.count}'
                 if active else 'Whiteboard')
        self.document_label.configure(text=label)
        self.prev_page_button.configure(state='normal' if active and self.document_page > 0 else 'disabled')
        self.next_page_button.configure(state='normal' if active and self.document_page + 1 < self.document.count else 'disabled')
        self.close_doc_button.configure(state='normal' if active else 'disabled')
        self.export_doc_button.configure(state='normal' if active else 'disabled')
        self.update_zoom_toolbar()

    # Keep the current pen settings for later use.
    def pen_settings(self):
        return self.color_index, self.board.brush_size, self.board.auto_shapes

    # Restore the pen settings after switching pages or boards.
    def restore_pen_settings(self, settings):
        self.color_index, self.board.brush_size, self.board.auto_shapes = settings
        self.board.color = COLORS[self.color_index][1]
        self.apply_smoothing()

    # Reset the document view and display the current page.
    def refresh_document(self):
        self.zoom = 1.0
        self.view_x, self.view_y = 0.0, float(TOP)
        self.pan_mode = False
        self.pan_start = None
        self.status_mode, self.status_progress = 'pause', 0.0
        self.layout_document_preview()
        self.background = self.document_background if self.document else None
        self.clean_display = self.board.render(self.background)
        self.update_zoom_toolbar()
        self.show_display()

    # Open a PDF or image while keeping the original whiteboard.
    def open_document(self):
        if self.document_busy or self.control.pending_clear:
            return
        with self.document_operation():
            path = filedialog.askopenfilename(parent=self.root, title='Open PDF or image',
                filetypes=[('PDF and images', ('*.pdf', '*.png', '*.jpg', '*.jpeg', '*.bmp', '*.webp', '*.tif', '*.tiff')),
                           ('All files', '*')])
            if not path:
                return
            if self.document and not messagebox.askyesno('Replace document',
                    'Replace the current document? Export first if you want to keep its annotations.', parent=self.root):
                return
            # Load the document before replacing the current board.
            candidate = None
            try:
                candidate = DocumentCanvas(path)
                background = candidate.background(0)
                new_board = ObjectDrawing(WIDTH, HEIGHT)
            except Exception as exc:
                if candidate is not None:
                    candidate.close()
                messagebox.showerror('Cannot open document', str(exc), parent=self.root)
                return
            settings = self.pen_settings()
            # Store the whiteboard so it can be restored later.
            if self.document is None:
                self.whiteboard_state = (self.board, self.textboxes, settings)
            else:
                self.document.close()
            self.document = candidate
            self.document_page = 0
            self.document_background = background
            self.board, self.textboxes = new_board, []
            self.document_pages = {0: (self.board, self.textboxes)}
            # White ink is invisible on most PDFs, so start with blue instead.
            if settings[0] == 0:
                settings = (2, settings[1], settings[2])
            self.restore_pen_settings(settings)
            self.refresh_document()
            self.notify('Document opened - annotate with gestures or voice')

    # Switch pages and keep the drawings for each page.
    def change_document_page(self, step):
        if self.document_busy or self.document is None or self.control.pending_clear:
            return
        index = self.document_page + step
        if not 0 <= index < self.document.count:
            return
        with self.document_operation():
            try:
                background = self.document.background(index)
                # Create a separate drawing board for a new page.
                if index not in self.document_pages:
                    self.document_pages[index] = (ObjectDrawing(WIDTH, HEIGHT), [])
            except Exception as exc:
                messagebox.showerror('Cannot open page', str(exc), parent=self.root)
                return
            settings = self.pen_settings()
            self.document_page = index
            self.document_background = background
            self.board, self.textboxes = self.document_pages[index]
            self.restore_pen_settings(settings)
            self.refresh_document()

    # Close the document and return to the original whiteboard.
    def close_document(self):
        if self.document_busy or self.document is None or self.control.pending_clear:
            return
        with self.document_operation():
            if not messagebox.askyesno('Close document',
                    'Return to the whiteboard? Document annotations will be discarded unless exported.', parent=self.root):
                return
            self.document.close()
            self.document = None
            self.document_background = None
            self.document_pages.clear()
            self.document_page = 0
            self.board, self.textboxes, settings = self.whiteboard_state
            self.whiteboard_state = None
            self.restore_pen_settings(settings)
            self.refresh_document()
            self.notify('Whiteboard restored')

    # Save all pages and their annotations as a new PDF.
    def export_document(self):
        if self.document_busy or self.document is None or self.control.pending_clear:
            return
        with self.document_operation():
            path = filedialog.asksaveasfilename(parent=self.root, title='Export annotated document',
                defaultextension='.pdf', filetypes=[('PDF', '*.pdf')],
                initialfile=self.document.path.stem + '_annotated.pdf')
            if not path:
                return
            if Path(path).resolve() == self.document.path.resolve():
                messagebox.showerror('Choose another file', 'The original document will not be overwritten.', parent=self.root)
                return
            pages = []
            try:
                # Combine each document page with its drawings and text.
                for index in range(self.document.count):
                    image = self.document.background(index)
                    if index in self.document_pages:
                        board, boxes = self.document_pages[index]
                        board.stop()
                        image = board.render(image)
                        for box in boxes:
                            box.draw(image, active=False, blink=False, controls=False)
                    rgb = cv2.cvtColor(image[TOP:BOTTOM], cv2.COLOR_BGR2RGB)
                    pages.append(Image.fromarray(rgb))
                pages[0].save(path, 'PDF', save_all=True, append_images=pages[1:], resolution=96.0)
            except Exception as exc:
                messagebox.showerror('Export failed', str(exc), parent=self.root)
                return
            finally:
                for page in pages:
                    page.close()
            self.notify('Exported: ' + Path(path).name)
            messagebox.showinfo('Export complete', 'Annotated PDF saved.', parent=self.root)

    # Create the main window, buttons, canvas, and event bindings.
    def build_ui(self):
        self.root = tk.Tk()
        self.root.title(WINDOW)
        self.scale = min(1.0, (self.root.winfo_screenwidth()-40)/WIDTH,
                         (self.root.winfo_screenheight()-245)/HEIGHT)
        self.view_width = int(WIDTH*self.scale)
        self.view_height = int(HEIGHT*self.scale)
        # Create the document controls.
        toolbar = tk.Frame(self.root)
        toolbar.pack(fill='x')
        tk.Button(toolbar, text='Open PDF / Image', command=self.open_document).pack(side='left')
        self.prev_page_button = tk.Button(toolbar, text='Previous', command=lambda: self.change_document_page(-1))
        self.prev_page_button.pack(side='left')
        self.next_page_button = tk.Button(toolbar, text='Next', command=lambda: self.change_document_page(1))
        self.next_page_button.pack(side='left')
        self.close_doc_button = tk.Button(toolbar, text='Whiteboard', command=self.close_document)
        self.close_doc_button.pack(side='left')
        self.export_doc_button = tk.Button(toolbar, text='Export PDF', command=self.export_document)
        self.export_doc_button.pack(side='left')
        self.document_label = tk.Label(toolbar, text='Whiteboard', anchor='w')
        self.document_label.pack(side='left', fill='x', expand=True, padx=4)
        # Create the zoom and pan controls.
        zoom_toolbar = tk.Frame(self.root)
        zoom_toolbar.pack(fill='x')
        self.zoom_out_button = tk.Button(zoom_toolbar, text='−', width=3,
                                         command=lambda: self.change_zoom(-.25))
        self.zoom_out_button.pack(side='left')
        self.zoom_label = tk.Label(zoom_toolbar, text='100%', width=6)
        self.zoom_label.pack(side='left')
        self.zoom_in_button = tk.Button(zoom_toolbar, text='+', width=3,
                                        command=lambda: self.change_zoom(.25))
        self.zoom_in_button.pack(side='left')
        self.fit_button = tk.Button(zoom_toolbar, text='Fit page', command=self.fit_page)
        self.fit_button.pack(side='left')
        self.pan_button = tk.Button(zoom_toolbar, text='Pan: OFF', command=self.toggle_pan)
        self.pan_button.pack(side='left')
        tk.Label(zoom_toolbar, text='Pan: click and drag; turn off to annotate').pack(side='left', padx=6)
        self.update_document_toolbar()
        # Create the canvas and webcam preview area.
        self.canvas_area = tk.Frame(self.root, bg='#202020')
        self.canvas_area.pack(fill='x')
        self.canvas = tk.Canvas(self.canvas_area, width=self.view_width, height=self.view_height,
                                highlightthickness=0, bg='black')
        self.canvas.pack(side='left')
        self.preview_width = min(240, max(120, self.root.winfo_screenwidth() // 5))
        self.preview_height = round(self.preview_width * 9 / 16)
        self.document_preview = tk.Frame(self.canvas_area, bg='#202020', padx=8, pady=8)
        tk.Label(self.document_preview, text='Live webcam', bg='#202020',
                 fg='white').pack(anchor='w')
        self.preview_image = tk.Label(self.document_preview, bg='black', borderwidth=0)
        self.preview_image.pack()
        self.preview_info = tk.Label(self.document_preview, text='Waiting for camera...',
                                     bg='#202020', fg='white', wraplength=self.preview_width,
                                     justify='left')
        self.preview_info.pack(anchor='w', pady=5)
        self.preview_photo = None
        self.voice_label = tk.Label(self.root, bg='#202020', fg='#eeeeee',
                                    justify='left', anchor='w', padx=8,
                                    wraplength=max(200, self.view_width - 16))
        self.voice_label.pack(fill='x')
        self.update_voice_status()
        self.root.resizable(False, False)
        self.image_item = self.canvas.create_image(0, 0, anchor='nw')
        # Connect mouse and keyboard events.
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
    # Make room for the webcam preview beside the document.
    def layout_document_preview(self):
        """Keep the live camera beside documents without covering annotations."""
        active = self.document is not None
        reserve = self.preview_width + 24 if active else 0
        self.scale = min(1.0, (self.root.winfo_screenwidth() - 40 - reserve) / WIDTH,
                         (self.root.winfo_screenheight() - 245) / HEIGHT)
        self.view_width = max(1, int(WIDTH * self.scale))
        self.view_height = max(1, int(HEIGHT * self.scale))
        self.canvas.configure(width=self.view_width, height=self.view_height)
        self.voice_label.configure(wraplength=max(200, self.view_width - 16))
        if active:
            self.document_preview.pack(side='left', anchor='n')
        else:
            self.document_preview.pack_forget()
            self.preview_image.configure(image='')
            self.preview_photo = None
            self.preview_info.configure(text='Waiting for camera...')

    # Update the webcam preview and hand count.
    def update_document_preview(self, frame, hands):
        preview = cv2.resize(frame, (self.preview_width, self.preview_height))
        rgb = cv2.cvtColor(preview, cv2.COLOR_BGR2RGB)
        self.preview_photo = ImageTk.PhotoImage(Image.fromarray(rgb), master=self.root)
        self.preview_image.configure(image=self.preview_photo)
        l_count = sum(_thumb_index_frame(h, WIDTH / HEIGHT) for h in hands)
        self.preview_info.configure(text=f'Hands: {len(hands)} | L poses: {l_count}/2')

    # Update the zoom percentage and available controls.
    def update_zoom_toolbar(self):
        if not hasattr(self, 'zoom_label'):
            return
        active = self.document is not None
        self.zoom_label.configure(text=f'{self.zoom * 100:.0f}%')
        self.zoom_in_button.configure(state='normal' if active and self.zoom < 3.0 else 'disabled')
        self.zoom_out_button.configure(state='normal' if active and self.zoom > 1.0 else 'disabled')
        self.fit_button.configure(state='normal' if active else 'disabled')
        self.pan_button.configure(state='normal' if active and self.zoom > 1.0 else 'disabled',
                                  text='Pan: ON' if self.pan_mode else 'Pan: OFF',
                                  relief='sunken' if self.pan_mode else 'raised')
        if hasattr(self, 'canvas'):
            self.canvas.configure(cursor='fleur' if self.pan_mode else '')

    # Keep the zoomed view inside the document.
    def clamp_view(self):
        self.view_x = max(0.0, min(WIDTH - WIDTH / self.zoom, self.view_x))
        self.view_y = max(float(TOP), min(BOTTOM - (BOTTOM - TOP) / self.zoom, self.view_y))

    # Convert screen coordinates to drawing board coordinates.
    def screen_to_board(self, x, y):
        if self.document is None:
            return x, y
        return self.view_x + x / self.zoom, self.view_y + (y - TOP) / self.zoom

    # Convert drawing board coordinates back to screen coordinates.
    def board_to_screen(self, x, y):
        if self.document is None:
            return x, y
        return (x - self.view_x) * self.zoom, TOP + (y - self.view_y) * self.zoom

    # Finish any active edits before changing the document view.
    def prepare_view_change(self):
        self.finish_edit()
        self.reset_voice_stroke()
        self.pinch.reset()
        self.clear_hold.update(False, time.monotonic())
        self.drag_mode = self.drag_start = None
        self.pan_start = None
        self.cursor_position = None
        self.hover_target = None
        # Retain the fixed header/footer until the next camera frame.
        previous = self.clean_display
        self.clean_display = self.board.render(self.background)
        self.clean_display[:TOP] = previous[:TOP]
        self.clean_display[BOTTOM:] = previous[BOTTOM:]

    # Zoom in or out while keeping the view centered.
    def change_zoom(self, step):
        if self.document is None or self.document_busy or self.control.pending_clear:
            return
        new_zoom = max(1.0, min(3.0, round(self.zoom + step, 2)))
        if new_zoom == self.zoom:
            return
        self.prepare_view_change()
        cx, cy = self.screen_to_board(WIDTH / 2, (TOP + BOTTOM) / 2)
        self.zoom = new_zoom
        self.view_x = cx - WIDTH / (2 * self.zoom)
        self.view_y = cy - (BOTTOM - TOP) / (2 * self.zoom)
        self.clamp_view()
        if self.zoom == 1.0:
            self.pan_mode = False
        self.update_zoom_toolbar()
        self.show_display()
        self.canvas.focus_set()

    # Return the document to its original zoom level.
    def fit_page(self):
        if self.document is None or self.document_busy or self.control.pending_clear:
            return
        self.prepare_view_change()
        self.zoom = 1.0
        self.view_x, self.view_y = 0.0, float(TOP)
        self.pan_mode = False
        self.update_zoom_toolbar()
        self.show_display()
        self.canvas.focus_set()

    # Turn mouse panning on or off.
    def toggle_pan(self):
        if (self.document is None or self.zoom <= 1.0 or self.document_busy
                or self.control.pending_clear):
            return
        self.prepare_view_change()
        self.pan_mode = not self.pan_mode
        self.status_mode = 'pause'
        self.status_progress = 0.0
        self.update_zoom_toolbar()
        self.show_display()
        self.canvas.focus_set()

    # Magnify the drawing area without changing the original artwork.
    def zoom_display(self, display):
        if self.document is None or self.zoom == 1.0:
            return display
        # Only the content area is magnified. Toolbars and webcam are fixed.
        inv = np.array([[1 / self.zoom, 0, self.view_x],
                        [0, 1 / self.zoom, self.view_y - TOP]], dtype=np.float32)
        content = display[TOP:BOTTOM].copy()
        display[TOP:BOTTOM] = cv2.warpAffine(
            content, inv, (WIDTH, BOTTOM - TOP),
            flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
            borderMode=cv2.BORDER_REPLICATE)
        return display

    # Adjust hand coordinates to match the zoomed document.
    def hands_in_document(self, hands):
        # PinchMove uses normalized coordinates. An equal scale on both axes
        # preserves its palm-to-pinch distance ratio and finger ordering.
        if self.document is None or self.zoom == 1.0:
            return hands
        result = []
        for hand in hands:
            landmarks = []
            for p in hand.landmark:
                x, y = self.screen_to_board(p.x * WIDTH, p.y * HEIGHT)
                landmarks.append(SimpleNamespace(x=x / WIDTH, y=y / HEIGHT,
                                                 z=getattr(p, 'z', 0.0) / self.zoom))
            result.append(SimpleNamespace(landmark=landmarks))
        return result

    # Display the current canvas, text boxes, and selection controls.
    def show_display(self):
        display = self.clean_display.copy()
        self.draw_textboxes(display, time.monotonic())
        self.pinch.draw(display)
        if self.document is not None:
            display = self.zoom_display(display)
            self.draw_status_overlay(display, self.status_mode, self.status_progress, time.monotonic())
        rgb = cv2.cvtColor(display, cv2.COLOR_BGR2RGB)
        if self.scale != 1.0:
            rgb = cv2.resize(rgb, (self.view_width, self.view_height))
        self.photo = ImageTk.PhotoImage(Image.fromarray(rgb), master=self.root)
        self.canvas.itemconfigure(self.image_item, image=self.photo)
    # Convert the mouse position to the correct canvas position.
    def mouse_point(self, event):
        x, y = event.x/self.scale, event.y/self.scale
        if self.document is not None:
            x = max(0, min(WIDTH-1, x))
            y = max(TOP, min(BOTTOM-1, y))
        x, y = self.screen_to_board(x, y)
        return round(x), round(y)

    # Start a mouse selection or pan.
    def mouse_down(self, event):
        if self.document_busy or self.control.pending_clear:
            return 'break'
        self.canvas.focus_set()
        if self.document is not None and not TOP <= event.y/self.scale < BOTTOM:
            return 'break'
        if self.pan_mode:
            self.pan_start = (event.x, event.y, self.view_x, self.view_y)
            return 'break'
        self.pinch.reset()
        self.finish_edit()
        x, y = self.mouse_point(event)
        self.on_mouse(cv2.EVENT_LBUTTONDOWN, x, y, 0, None)
        self.show_display()
        return 'break'
    # Move a text box, resize it, or pan the document.
    def mouse_drag(self, event):
        if self.document_busy or self.control.pending_clear:
            return 'break'
        # Move the visible document area while panning.
        if self.pan_mode:
            if self.pan_start is not None:
                x0, y0, left, top = self.pan_start
                self.view_x = left - (event.x - x0) / (self.scale * self.zoom)
                self.view_y = top - (event.y - y0) / (self.scale * self.zoom)
                self.clamp_view()
                self.show_display()
            return 'break'
        x, y = self.mouse_point(event)
        self.on_mouse(cv2.EVENT_MOUSEMOVE, x, y, 0, None)
        self.show_display()
        return 'break'

    # Finish dragging and open the text editor if needed.
    def mouse_up(self, event):
        if self.document_busy or self.control.pending_clear:
            return 'break'
        if self.pan_mode:
            self.pan_start = None
            return 'break'
        x, y = self.mouse_point(event)
        self.on_mouse(cv2.EVENT_LBUTTONUP, x, y, 0, None)
        if self.text_editing():
            self.begin_edit()
        self.show_display()
        return 'break'
    # Open the text editor inside the selected text box.
    def begin_edit(self):
        box = self.active_textbox
        if box is None or self.editor is not None:
            return
        left, top = self.board_to_screen(box.x+12, box.y+12)
        right, bottom = self.board_to_screen(box.x+box.w-12, box.y+box.h-12)
        if self.document is not None:
            left, top = max(0, left), max(TOP, top)
            right, bottom = min(WIDTH, right), min(BOTTOM, bottom)
            if right-left < 20 or bottom-top < 20:
                box.editing = False
                self.notify('Pan or zoom out to edit this text box')
                return
        box.editing = True
        b,g,r = box.color
        color = f'#{r:02x}{g:02x}{b:02x}'
        self.editor = tk.Text(self.canvas, wrap='word', bg='#101010', fg=color,
                              insertbackground=color, relief='flat', borderwidth=0,
                              highlightthickness=0, font=('Helvetica', max(10, round(15 * self.zoom * self.scale)) if self.document is not None else 15), undo=True)
        self.editor.insert('1.0', box.text)
        self.editor.mark_set('insert', 'end-1c')
        self.editor_item = self.canvas.create_window(
            round(left*self.scale), round(top*self.scale),
            width=max(1, round((right-left)*self.scale)),
            height=max(1, round((bottom-top)*self.scale)), anchor='nw', window=self.editor)
        self.editor.bind('<Return>', self.finish_edit_event)
        self.editor.bind('<Escape>', self.finish_edit_event)
        self.editor.bind('<FocusOut>', self.finish_edit_event)
        self.editor.focus_set()
        self.root.after_idle(lambda: self.editor.focus_force() if self.editor else None)
    # Finish text editing when an editing event occurs.
    def finish_edit_event(self, event=None):
        self.finish_edit()
        return 'break'
    # Save the typed text and close the editor.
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
    # Start the application in webcam mode or demo mode.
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
        if self.voice_at_start:
            self.toggle_voice()
        self.root.after(60, self.voice_tick)
        self.root.mainloop()
    # Process each webcam frame and update the drawing and display.
    def tick(self):
        if self.stop_event.is_set():
            return
        if self.document_busy:
            self.root.after(15, self.tick)
            return
        with self.frame_lock:
            packet, self.latest = self.latest, None
        # Handle missing frames or camera errors.
        if packet is None:
            if self.pinch.last is not None and time.monotonic()-self.pinch.last > .4:
                self.pinch.reset()
                self.show_display()
            if self.camera_error:
                if self.document is not None:
                    self.preview_image.configure(image='')
                    self.preview_photo = None
                    self.preview_info.configure(text=self.camera_error[:100])
                self.board.stop()
                self.clear_hold.update(False)
                self.clean_display = self.board.render(self.background)
                cv2.putText(self.clean_display, self.camera_error[:100], (15, 35), 0, .65, (0,220,255), 2)
                self.show_display()
            self.root.after(15, self.tick)
            return
        frame, hands, t0, t1, t2 = packet
        now = time.monotonic()
        # Detect the hand gesture and choose the current tool.
        gesture = self.recognizer.recognizeGestures(hands, now)
        mode = self.control.resolve(gesture, hand_present=bool(hands))
        if self.pan_mode:
            mode = 'pause'
        # Check whether a pinch gesture is moving an object.
        pinch_hands = self.hands_in_document(hands)
        pinch_in_view = (self.document is None or not hands or
                         TOP <= hands[0].landmark[8].y * HEIGHT < BOTTOM)
        if self.pinch.update(pinch_hands, now, self.board, self.textboxes,
                             enabled=not self.pan_mode and pinch_in_view
                             and not self.text_editing() and self.drag_mode is None
                             and not self.control.pending_clear
                             and mode not in ('color', 'clear', 'textbox')):
            self.board.stop()
            mode = 'move'
            if self.pinch.grabbed and self.pinch.target in self.textboxes:
                self.set_active_textbox(self.pinch.target)
        # Apply a color chosen using the thumbs-up gesture.
        choice = self.recognizer.color_choice if not self.text_editing() and self.drag_mode is None else None
        if choice is not None and not self.control.pending_clear and not self.pan_mode:
            self.board.stop()
            self.color_index = choice
            self.board.color = COLORS[choice][1]
            if self.active_textbox is not None:
                self.active_textbox.color = COLORS[choice][1]
            self.notify('Color selected: ' + COLORS[choice][0])
        # Create a text box when the frame gesture is completed.
        if (self.recognizer.textbox_request is not None and not self.text_editing()
                and self.drag_mode is None and not self.control.pending_clear and not self.pan_mode):
            self.board.stop()
            self.create_textbox_from_rect(self.recognizer.textbox_request)
        self.fps = 0.9 * self.fps + 0.1 / max(now - self.last_frame, 1e-6)
        self.last_frame = now
        # Check whether both hands have been held up long enough to clear.
        clear, progress = self.clear_hold.update(mode == 'clear' and not self.text_editing() and self.drag_mode is None, now)
        if clear:
            self.pinch.reset()
            self.board.clearCanvas()
            self.textboxes.clear()
            self.active_textbox = None
            self.control.cancel()
            self.notify('Board cleared - lower hands to continue')
        # Find the drawing cursor using the main hand.
        primary = self.recognizer.primary
        point = None
        if hands and primary is not None:
            p = primary.landmark
            # Use the palm for gesture erasing and the fingertip otherwise.
            if mode == 'erase' and gesture == 'erase':
                x = sum(p[i].x for i in (0, 5, 9, 13, 17)) / 5
                y = sum(p[i].y for i in (0, 5, 9, 13, 17)) / 5
            else:
                x, y = p[8].x, p[8].y
            screen_point = (max(0, min(WIDTH - 1, int(x * WIDTH))),
                            max(0, min(HEIGHT - 1, int(y * HEIGHT))))
            if not self.control.pending_clear and not self.pan_mode:
                self.select_color(screen_point, gesture, now)
            else:
                self.hover_target = None
            if not self.pan_mode and (self.document is None or TOP <= screen_point[1] < BOTTOM):
                px, py = self.screen_to_board(*screen_point)
                point = (max(0, min(WIDTH-1, int(px))), max(0, min(HEIGHT-1, int(py))))
        else:
            self.hover_target = None
        # Only draw when the user is not editing, panning, or confirming a clear.
        draw_allowed = (not self.text_editing() and self.drag_mode is None
                        and not self.control.pending_clear and not self.pan_mode)
        if point and TOP <= point[1] < BOTTOM and mode in ('draw', 'highlight', 'erase') and draw_allowed:
            self.board.stroke(point, mode)
            if mode in ('draw', 'highlight') and self.board.previous:
                self.raw_trail.append(point)
                self.pen_trail.append(self.board.previous)
        else:
            self.board.stop()
            self.raw_trail.clear()
            self.pen_trail.clear()
        # Choose the document, webcam, or black canvas background.
        background = (self.document_background if self.document is not None
                      else frame if self.webcam_background else None)
        self.background = background
        display = self.board.render(background)
        cv2.rectangle(display, (0, 0), (WIDTH, TOP), (32, 32, 32), -1)
        cv2.rectangle(display, (0, BOTTOM), (WIDTH, HEIGHT), (32, 32, 32), -1)
        shapes = 'ON' if self.board.auto_shapes else 'OFF'
        label = f'Gesture Painting | {mode.upper()} | Auto-shapes: {shapes} | {self.fps:.0f} fps'
        cv2.putText(display, label, (15, 30), 0, 0.7, (255, 255, 255), 2)
        cv2.putText(display, f'Brush: {self.board.brush_size} | {COLORS[self.color_index][0]} | Smoothing {self.smoothing}/{len(SMOOTHING_LEVELS) - 1}',
                    (15, 60), 0, 0.5, (200, 200, 200), 1)
        # Draw the color selection boxes.
        for i, (name, color) in enumerate(COLORS):
            left = 650 + i * 130
            cv2.rectangle(display, (left, 10), (left + 120, 65), color, 2 if i != self.color_index else 4)
            cv2.putText(display, f'{i + 1}: {name}', (left + 10, 43), 0, 0.55, color, 1)
        # In document mode the webcam is shown in its own panel.
        if self.document is not None:
            self.update_document_preview(frame, hands)
        else:
            preview = cv2.resize(frame, (240, 135))
            display[TOP:TOP + 135, WIDTH - 240:WIDTH] = preview
            l_count = sum(_thumb_index_frame(h, WIDTH / HEIGHT) for h in hands)
            cv2.putText(display, f'Hands: {len(hands)} | L poses: {l_count}/2',
                        (WIDTH-238, TOP+152), 0, .48, (0,220,255), 1)
        # Update the drawing cursor position.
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
        self.status_mode, self.status_progress = mode, progress
        if self.document is None:
            self.draw_status_overlay(display, mode, progress, now)
        self.clean_display = display
        self.show_display()
        t3 = time.perf_counter()
        # Track how long camera capture, hand tracking, and drawing take.
        sample = ((t1-t0)*1000, (t2-t1)*1000, (t3-t2)*1000)
        self.times = [0.9*old+0.1*new for old,new in zip(self.times,sample)]
        self.root.after(1, self.tick)
    # Show gesture progress and optional debug information.
    def draw_status_overlay(self, display, mode, progress, now):
        if self.debug:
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
        if self.document is not None and self.pan_mode:
            cv2.putText(display, 'PAN: drag with mouse; turn Pan off to annotate',
                        (20, 110), 0, .55, (0, 220, 255), 2)

    # Handle the keyboard shortcuts for the application.
    def native_key(self, event):
        if self.document_busy:
            return 'break'
        if self.control.pending_clear and event.keysym == 'Escape':
            self.control.cancel()
            self.voice_notice = 'Clear cancelled'
            self.update_voice_status()
            return 'break'
        if self.control.pending_clear and event.char.lower() not in ('v', 'g', 'q'):
            return 'break'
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
        if key == ord('v'):
            self.toggle_voice()
        elif key == ord('g'):
            self.reset_voice_stroke()
            self.control.apply(parse_command('gesture mode'), time.monotonic())
            self.voice_notice = 'Gesture tools restored'
            self.update_voice_status()
        elif key == ord('d'):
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
            if self.document is not None:
                self.notify('Close document to use webcam background')
            else:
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
    # Close the app and stop its background work.
    def close_program(self):
        if self.document_busy:
            return
        if self.document is not None:
            with self.document_operation():
                if not messagebox.askyesno('Quit Gesture Painting',
                        'Close the app? Export your document first to keep its annotations.', parent=self.root):
                    return
                self.document.close()
        self.voice.stop()
        self.stop_event.set()
        if self.root is not None:
            self.root.destroy()


# Read the terminal arguments and start the program.
if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--camera', type=int, default=0)
    parser.add_argument('--demo', action='store_true', help='Test mouse and text without a webcam')
    parser.add_argument('--voice', action='store_true', help='Enable microphone commands (Whisper)')
    parser.add_argument('--microphone', type=int, default=None, help='Microphone index')
    parser.add_argument('--language', default='en-US', help='Speech recognition locale')
    args = parser.parse_args()
    GesturePainting(args.camera, args.voice, args.microphone, args.language).run(demo=args.demo)
