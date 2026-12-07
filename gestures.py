"""Gesture recognition with filtering to prevent accidental switching."""

import math
import time
from collections import deque


DEFAULT_ASPECT = 1280 / 720


def distance(a, b, aspect=DEFAULT_ASPECT):
    return math.hypot((a.x - b.x) * aspect, a.y - b.y)


def fingers_up(hand, aspect=DEFAULT_ASPECT):
    """Return (index, middle, ring, pinky) as booleans."""
    p = hand.landmark
    return tuple(p[tip].y < p[pip].y for tip, pip in
                 ((8, 6), (12, 10), (16, 14), (20, 18)))


def is_thumbs_up(hand, aspect=DEFAULT_ASPECT):
    """Detect an upright extended thumb with the other four fingers curled."""
    p = hand.landmark

    def v(i, j):
        return ((p[i].x - p[j].x) * aspect, p[i].y - p[j].y)

    def d(i, j):
        return math.hypot(*v(i, j))

    palm = max(d(5, 17), d(0, 9))
    if palm < .015:
        return False
    a, b = v(2, 3), v(4, 3)
    denom = math.hypot(*a) * math.hypot(*b)
    if denom < 1e-8 or sum(x * y for x, y in zip(a, b)) / denom > -.5:
        return False
    dx, dy = v(4, 2)
    if -dy < .40 * palm or -dy < .8 * abs(dx):
        return False
    if p[4].y >= p[3].y or d(4, 2) < .50 * palm:
        return False
    for mcp, pip, tip in ((5, 6, 8), (9, 10, 12), (13, 14, 16), (17, 18, 20)):
        if d(tip, mcp) > 1.45 * d(pip, mcp):
            return False
    return True


def color_finger_count(hand, aspect=DEFAULT_ASPECT):
    """Count consecutive raised fingers starting at index; ignore thumb."""
    states = fingers_up(hand, aspect)
    count = sum(states)
    return count if states == tuple(i < count for i in range(4)) else None


def classify(fingers):
    """Recognize drawing, highlighting, erasing, and pausing."""
    index, middle, ring, pinky = fingers
    if index and middle and ring and pinky:
        return 'erase'
    if index and middle and ring and not pinky:
        return 'highlight'
    if index and middle and not ring and not pinky:
        return 'draw'
    return 'pause'


def _thumb_index_frame(hand, aspect=DEFAULT_ASPECT):
    """Rotation-independent L pose: straight index, spread thumb, curled fingers."""
    p = hand.landmark
    def vec(a, b):
        return ((p[b].x-p[a].x)*aspect, p[b].y-p[a].y)
    def length(v):
        return math.hypot(*v)
    def cosine(a, b):
        return sum(x*y for x,y in zip(a,b))/max(length(a)*length(b), 1e-9)
    def d(a,b):
        return length(vec(a,b))
    palm = max(d(5,17), d(0,9))
    if palm < .012:
        return False
    if cosine(vec(5,6), vec(6,8)) < .45 or d(5,8) < .55*palm:
        return False
    # At least two of the other fingers must be curled. Allow one noisy landmark.
    curled = sum(cosine(vec(m,j), vec(j,t)) < .45 or d(m,t) < 1.35*d(m,j)
                 for m,j,t in ((9,10,12),(13,14,16),(17,18,20)))
    if curled < 2:
        return False
    if d(2,4) < .30*palm or d(4,8) < .55*palm:
        return False
    return abs(cosine(vec(5,8), vec(2,4))) < .80


def textbox_frame_rect(hands, aspect=DEFAULT_ASPECT):
    """Return normalized (left, top, right, bottom) for a 2-hand frame gesture."""
    if len(hands) < 2:
        return None
    hands = hands[:2]
    if not all(_thumb_index_frame(h, aspect) for h in hands):
        return None
    points = []
    for hand in hands:
        p = hand.landmark
        points.extend([(p[4].x, p[4].y), (p[8].x, p[8].y)])
    xs = [x for x, _ in points]
    ys = [y for _, y in points]
    left, right = max(0.0, min(xs)), min(1.0, max(xs))
    top, bottom = max(0.0, min(ys)), min(1.0, max(ys))
    width = right - left
    height = bottom - top
    if width * aspect < 0.055 or height < 0.055:
        return None
    ratio = (width * aspect) / max(height, 1e-6)
    if ratio < 0.30 or ratio > 4.0:
        return None
    return left, top, right, bottom


class GestureRecognition:
    def __init__(
        self,
        history_size=5,
        votes_required=5,
        missing_grace_frames=2,
        pause_votes=3,
        clear_grace_frames=3,
        aspect=DEFAULT_ASPECT,
    ):
        self.mode = 'pause'
        self.primary = None
        self.aspect = aspect
        self._recent = deque(maxlen=history_size)
        self._votes = {
            'pause': pause_votes,
            'draw': votes_required,
            'clear': votes_required,
            'highlight': votes_required + 1,
            'erase': votes_required + 1,
        }
        self._missing_grace_frames = missing_grace_frames
        self._missing_frames = 0
        self._clear_grace_frames = clear_grace_frames
        self._clear_lost = 0
        self._primary_wrist = None

        self.color_state = 'idle'
        self.color_choice = None
        self.color_count = None
        self.color_progress = 0.0
        self._thumb_since = None
        self._color_since = None
        self._color_started = None
        self._release_since = None
        self._color_last_frame = None

        self.textbox_request = None
        self.textbox_progress = 0.0
        self.textbox_rect = None
        self._textbox_since = None
        self._textbox_lock = False
        self._textbox_lost = None

    def _textbox_mode(self, hands, now):
        self.textbox_request = None
        rect = textbox_frame_rect(hands, self.aspect) if len(hands) >= 2 else None
        if rect is None:
            self._textbox_since = None
            self.textbox_progress = 0.0
            self.textbox_rect = None
            if self._textbox_lost is None:
                self._textbox_lost = now
            if now - self._textbox_lost >= .35:
                self._textbox_lock = False
            return False
        self._textbox_lost = None
        self.textbox_rect = rect
        if self._textbox_lock:
            self.textbox_progress = 1.0
            return True
        if self._textbox_since is None:
            self._textbox_since = now
        self.textbox_progress = min(1.0, (now - self._textbox_since) / 0.5)
        if self.textbox_progress >= 1.0:
            self.textbox_request = rect
            self._textbox_lock = True
        return True

    def _color_mode(self, hands, now):
        """Thumbs up for 0.5 s, release thumb, count for 0.6 s, then lower fingers.

        Return True whenever ordinary drawing gestures must be suppressed.
        """
        self.color_choice = None
        if self._color_last_frame is not None and now - self._color_last_frame > .35:
            self._thumb_since = self._color_since = self._release_since = None
            self.color_count = None
        self._color_last_frame = now
        self.color_progress = 0.0
        hand = self.primary if len(hands) == 1 else None
        thumb = hand is not None and is_thumbs_up(hand, self.aspect)
        count = color_finger_count(hand, self.aspect) if hand is not None else None
        if self.color_state == 'idle':
            if not thumb:
                self._thumb_since = None
                return False
            if self._thumb_since is None:
                self._thumb_since = now
            self.color_progress = min(1., (now - self._thumb_since) / .5)
            if self.color_progress >= 1:
                self.color_state = 'release_thumb'
                self._color_started = now
                self._thumb_since = None
            return True
        if self.color_state in ('release_thumb', 'choose') and now - self._color_started > 12:
            self.color_state = 'release'
            self._release_since = None
        if self.color_state == 'release_thumb':
            if hand is not None and not thumb:
                self.color_state = 'choose'
            return True
        if self.color_state == 'choose':
            if thumb or count not in (1, 2, 3, 4):
                self.color_count = None
                self._color_since = None
                return True
            if count != self.color_count or self._color_since is None:
                self.color_count = count
                self._color_since = now
            self.color_progress = min(1., (now - self._color_since) / .6)
            if self.color_progress >= 1:
                self.color_choice = count - 1
                self.color_state = 'release'
                self._release_since = None
            return True
        neutral = not hands or (hand is not None and count == 0 and not thumb)
        if neutral:
            if self._release_since is None:
                self._release_since = now
            if now - self._release_since >= .3:
                self.color_state = 'idle'
                self.color_count = None
                self._release_since = None
        else:
            self._release_since = None
        return True

    def isHandOpen(self, hand):
        return all(fingers_up(hand, self.aspect))

    def _pick_primary(self, hands):
        if len(hands) == 1 or self._primary_wrist is None:
            chosen = hands[0]
        else:
            px, py = self._primary_wrist

            def gap(hand):
                wrist = hand.landmark[0]
                return math.hypot((wrist.x - px) * self.aspect, wrist.y - py)

            chosen = min(hands, key=gap)
        wrist = chosen.landmark[0]
        self._primary_wrist = wrist.x, wrist.y
        return chosen

    def _detect_gesture(self, hands, primary):
        if len(hands) >= 2 and all(self.isHandOpen(h) for h in hands[:2]):
            return 'clear'
        return classify(fingers_up(primary, self.aspect))

    def _drop_to_pause(self):
        self.mode = 'pause'
        self._recent.clear()
        self._clear_lost = 0

    def recognizeGestures(self, hands, now=None):
        if now is None:
            now = time.monotonic()
        self.primary = self._pick_primary(hands) if hands else None
        self.color_choice = None
        if self._textbox_mode(hands, now):
            self._recent.clear()
            self.mode = 'textbox'
            return self.mode
        if self._color_mode(hands, now):
            self._recent.clear()
            self.mode = 'color'
            return self.mode
        if not hands:
            self.primary = None
            self._primary_wrist = None
            self._drop_to_pause()
            return self.mode
        observed = self._detect_gesture(hands, self.primary)
        self._recent.append(observed)
        needed = len(self._recent) // 2 + 1
        self.mode = observed if self._recent.count(observed) >= needed else 'pause'
        return self.mode


class ClearHold:
    def __init__(self, seconds=2.0):
        self.seconds = seconds
        self.started = None
        self.fired = False

    def update(self, active, now=None):
        if now is None:
            now = time.monotonic()
        if not active:
            self.started = None
            self.fired = False
            return False, 0.0
        if self.started is None:
            self.started = now
        progress = min(1.0, (now - self.started) / self.seconds)
        if progress >= 1.0 and not self.fired:
            self.fired = True
            return True, 1.0
        return False, progress

