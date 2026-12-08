
"""Offline voice assistance using Faster Whisper."""

from dataclasses import dataclass
from queue import Empty, Queue
from threading import Event, Thread
import re
import time


COLOR_NAMES = ('white', 'green', 'blue', 'pink')


@dataclass(frozen=True)
class Command:
    action: str
    value: str = ''


def parse_command(text):
    """Recognize supported voice commands."""

    # Clean up the spoken text before checking for a command.
    text = re.sub(r'[^a-z ]', ' ', text.lower())
    text = ' '.join(text.split())

    if text.startswith('canvas '):
        text = text[7:]

    if text.startswith('please '):
        text = text[7:]

    if text.endswith(' please'):
        text = text[:-7]

    # Match different ways of saying the same command.
    phrases = {
        'highlight mode': Command('tool', 'highlight'),
        'highlighter mode': Command('tool', 'highlight'),
        'highlight': Command('tool', 'highlight'),
        'highlighter': Command('tool', 'highlight'),

        'drawing mode': Command('tool', 'draw'),
        'draw mode': Command('tool', 'draw'),
        'pen mode': Command('tool', 'draw'),
        'draw': Command('tool', 'draw'),
        'drawing': Command('tool', 'draw'),

        'eraser mode': Command('tool', 'erase'),
        'erase mode': Command('tool', 'erase'),
        'eraser': Command('tool', 'erase'),
        'erase': Command('tool', 'erase'),

        'gesture mode': Command('gesture'),
        'gestures': Command('gesture'),

        'clear screen': Command('clear'),
        'clear the screen': Command('clear'),
        'clear board': Command('clear'),
        'clear the board': Command('clear'),
        'clear canvas': Command('clear'),
        'clear the canvas': Command('clear'),

        'confirm clear': Command('confirm'),
        'cancel': Command('cancel'),
        'cancel clear': Command('cancel'),
    }

    if text in phrases:
        return phrases[text]

    if text in COLOR_NAMES:
        return Command('color', text)

    # Check for color commands.
    match = re.fullmatch(
        r'(?:change (?:the )?(?:color|colour) to|'
        r'(?:color|colour)|'
        r'change (?:color|colour)|'
        r'set (?:the )?(?:color|colour) to|'
        r'change to|switch to|use) '
        r'(white|green|blue|pink)',
        text
    )

    return Command('color', match.group(1)) if match else None


class ToolControl:
    """Voice selects tools while gestures control drawing."""

    def __init__(self, confirmation_seconds=10.0):
        self.tool = None
        self.confirmation_seconds = confirmation_seconds
        self.clear_requested_at = None
        self.clear_deadline = None

    def expire(self, now):

        if self.clear_deadline is not None and now >= self.clear_deadline:
            self.cancel()
            return True

        return False

    @property
    def pending_clear(self):
        return self.clear_deadline is not None

    def cancel(self):
        self.clear_requested_at = None
        self.clear_deadline = None

    def apply(self, command, now, captured_at=None):

        expired = self.expire(now)

        # Ask for confirmation before clearing the canvas.
        if command.action == 'clear':

            self.clear_requested_at = now
            self.clear_deadline = now + self.confirmation_seconds

            return (
                'Say "confirm clear" or "cancel" within 10 seconds',
                False
            )

        if command.action == 'confirm':

            # Ignore confirmations recorded before the clear request.
            fresh = captured_at is None or (
                self.clear_requested_at is not None
                and captured_at >= self.clear_requested_at
            )

            if self.pending_clear and fresh:

                self.cancel()

                return 'Board cleared', True

            return (
                'Clear request expired'
                if expired else 'No fresh clear confirmation'
            ), False

        if command.action == 'cancel':

            self.cancel()

            return 'Clear cancelled', False

        self.cancel()

        if command.action == 'tool':

            self.tool = command.value

            return 'Selected tool: ' + command.value, False

        if command.action == 'gesture':

            self.tool = None

            return 'Gesture tool selection restored', False

        if command.action == 'color':

            return 'Pen color: ' + command.value, False

        return 'Command not supported', False

    def resolve(self, gesture, hand_present=True):

        if not hand_present or self.pending_clear:
            return 'pause'

        if self.tool is None:
            return gesture

        # Keep the voice-selected tool while drawing with gestures.
        if gesture in ('draw', 'highlight'):
            return self.tool

        return gesture


@dataclass(frozen=True)
class VoiceEvent:

    kind: str
    text: str
    captured_at: float
    completed_at: float


class VoiceListener:
    """Runs Faster Whisper separately from hand tracking."""

    def __init__(
        self,
        microphone_index=None,
        language='en-US'
    ):

        self.microphone_index = microphone_index
        self.language = language

        # Pass voice updates to the main program.
        self.events = Queue(maxsize=32)

        self._stop = Event()
        self._thread = None
        self._enabled = False

        # Keep the model loaded when voice is toggled off.
        self.model = None

    @property
    def enabled(self):
        return self._enabled

    def _flush(self):

        while True:

            try:
                self.events.get_nowait()

            except Empty:
                return

    def start(self):

        if self._thread and self._thread.is_alive():
            return False

        self._flush()
        self._stop.clear()

        self._enabled = True

        # Run voice recognition without blocking hand tracking.
        self._thread = Thread(
            target=self._run,
            name='voice-listener',
            daemon=True
        )

        self._thread.start()

        return True

    def stop(self):

        self._enabled = False

        self._stop.set()
        self._flush()

    def poll(self):

        result = []

        while True:

            try:
                result.append(self.events.get_nowait())

            except Empty:
                return result

    def _post(self, kind, text, captured_at=None):

        if self._stop.is_set():
            return

        now = time.monotonic()

        event = VoiceEvent(
            kind,
            text,
            now if captured_at is None else captured_at,
            now
        )

        # Drop the oldest update if the queue is full.
        if self.events.full():

            try:
                self.events.get_nowait()

            except Empty:
                pass

        self.events.put_nowait(event)

    def _run(self):

        try:

            import speech_recognition as sr
            import numpy as np

            from faster_whisper import WhisperModel

            # Load Whisper only once.
            if self.model is None:

                print("Loading Faster Whisper model...")

                self._post(
                    'status',
                    'Loading Whisper model'
                )

                self.model = WhisperModel(
                    "base.en",
                    device="cpu",
                    compute_type="int8",
                    cpu_threads=2,
                    num_workers=1
                )

            if self._stop.is_set():
                return

            recognizer = sr.Recognizer()

            # Detect the end of spoken commands.
            recognizer.pause_threshold = 0.5
            recognizer.phrase_threshold = 0.2
            recognizer.non_speaking_duration = 0.3

            recognizer.dynamic_energy_threshold = True

            print("Faster Whisper loaded.")

            with sr.Microphone(
                device_index=self.microphone_index
            ) as source:

                self._post(
                    'status',
                    'Calibrating microphone - keep quiet'
                )

                # Adjust the microphone for background noise.
                recognizer.adjust_for_ambient_noise(
                    source,
                    duration=1
                )

                print("Microphone ready.")

                print(
                    "Energy threshold:",
                    recognizer.energy_threshold
                )

                while not self._stop.is_set():

                    self._post(
                        'status',
                        'Listening (Whisper offline)'
                    )

                    try:

                        audio = recognizer.listen(
                            source,
                            timeout=1,
                            phrase_time_limit=5
                        )

                    except sr.WaitTimeoutError:

                        continue

                    duration = len(audio.frame_data) / (
                        audio.sample_rate * audio.sample_width
                    )

                    # Record when the spoken command began.
                    captured_at = time.monotonic() - duration

                    if self._stop.is_set():
                        break

                    self._post(
                        'status',
                        'Recognizing speech'
                    )

                    # Convert microphone audio into Whisper's format.
                    samples = np.frombuffer(
                        audio.get_raw_data(
                            convert_rate=16000,
                            convert_width=2
                        ),
                        dtype=np.int16
                    ).astype(np.float32) / 32768.0

                    if samples.size == 0:
                        continue

                    # Recognize speech locally.
                    segments, _ = self.model.transcribe(
                        samples,
                        language="en",
                        beam_size=3,
                        temperature=0.0,
                        condition_on_previous_text=False,
                        without_timestamps=True,
                        vad_filter=False
                    )

                    text = " ".join(
                        segment.text for segment in segments
                    ).strip()

                    if self._stop.is_set():
                        break

                    if not text:

                        self._post(
                            'notice',
                            'Speech not understood - try again'
                        )

                        continue

                    print("Heard:", text)

                    command = parse_command(text)

                    if command is None:

                        print("Command not recognized:", text)

                    else:

                        print(
                            "Recognized command:",
                            command.action,
                            command.value
                        )

                    self._post(
                        'text',
                        text,
                        captured_at
                    )

        except ImportError as exc:

            print("Dependency error:", exc)

            self._post(
                'error',
                'Install Faster Whisper and voice dependencies'
            )

        except Exception as exc:

            print(
                "Voice error:",
                type(exc).__name__,
                str(exc)
            )

            self._post(
                'error',
                'Voice error: ' + str(exc)[:130]
            )

        finally:

            self._enabled = False

            print("Voice assistance stopped.")


if __name__ == '__main__':

    import argparse

    parser = argparse.ArgumentParser(
        description='Voice assistance microphone settings'
    )

    parser.add_argument(
        '--list-microphones',
        action='store_true'
    )

    args = parser.parse_args()

    # List available microphone devices when requested.
    if args.list_microphones:

        try:

            import speech_recognition as sr

            for index, name in enumerate(
                sr.Microphone.list_microphone_names()
            ):

                print(f'{index}: {name}')

        except Exception as exc:

            print("Microphone error:", exc)

    else:

        parser.print_help()


