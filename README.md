# Gesture Painting

For CSCI-4250 Human Computer Interaction, this project explores drawing with webcam hand gestures. It includes a blackboard, a live-camera background option, colors, a highlighter, area erasing, whole-board clearing, smoothing, automatic shape correction, movable drawings and shapes, editable text boxes, PDF and image annotation, zooming and panning, and optional voice commands using Faster Whisper.

**Milestone 1**

We set up the GitHub repository and chose Python for the project. We divided the code into separate files for the main program, hand tracking, gesture recognition, and drawing. We created the basic program structure with function names and comments explaining their purpose. We also organized the project timeline and assigned tasks to team members.

**Milestone 2**

We started working on hand tracking through the webcam and creating functions to recognize gestures. This provided the starting point for controlling the drawing tools through hand movements. We also updated the documentation to explain how the modules would work together.

**Milestone 3**

We connected gesture recognition to the drawing functions so users could draw using hand movements. We began testing the modules together and checking basic gestures for accuracy and responsiveness. During testing, we noticed that lighting conditions and certain hand movements affected tracking accuracy.

**Milestone 4**

We focused on making drawing smoother and reducing sudden jumps in hand tracking. We added adjustable smoothing, improved gesture detection, and worked on keeping the same hand selected when multiple hands appeared on the screen. We updated the README with setup instructions, drawing, highlighting, erasing, automatic shapes, and current limitations. We also wrote a usability test plan and demonstrated the latest features.


We also added voice assistance so users could change colors, switch drawing modes, and clear the screen by speaking. This reduced the number of gestures users needed to remember. The clear screen command required confirmation to help prevent accidentally deleting their work. We also added voice setup instructions and commands to the README.
## Installation and setup

Download the project from GitHub (select the `my-version` branch if you want this version), extract the ZIP if needed, and open the folder containing `main.py` in VS Code or PyCharm. Open the integrated terminal from that folder.

Python 3.12 (64-bit) is recommended for both Mac and Windows. Python 3.11 is also an option for the pinned MediaPipe packages. Install Python from [python.org](https://www.python.org/downloads/) if needed. Use the same virtual environment for every installation and when running the app. Do not copy a virtual environment from another computer.

### Run on Mac

Run each command separately in Terminal:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install Pillow pypdfium2
python main.py
```

If Python 3.11 is installed instead, use `python3.11` in the first command. Allow camera access for your IDE or Terminal in System Settings > Privacy & Security > Camera.

### Run on Windows

Install 64-bit Python 3.12 and make sure the Python launcher is available. Open PowerShell in VS Code or PyCharm and run:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install Pillow pypdfium2
python main.py
```

If PowerShell blocks the activation script, use the virtual environment's Python directly instead of changing your execution policy:

```powershell
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip install Pillow pypdfium2
.\.venv\Scripts\python.exe main.py
```

If you use Command Prompt instead of PowerShell, activate with `.venv\Scripts\activate.bat`. On Windows 11, allow camera access and desktop app access under Settings > Privacy & security > Camera (on Windows 10, Settings > Privacy > Camera).

### Running the app again

After the initial installation, activate the existing environment and run the app. There is no need to reinstall packages each time.

Mac:

```bash
source .venv/bin/activate
python main.py
```

Windows (PowerShell):

```powershell
.\.venv\Scripts\Activate.ps1
python main.py
```

The current version defaults to camera **0**. If the webcam does not open, close other programs using it and try another camera index:

```bash
python main.py --camera 1
```

You can also run `python main.py --demo` to test mouse and text controls without a webcam. In PyCharm or VS Code, select the interpreter inside `.venv` if the IDE uses a different Python version. Copy only the commands inside the code blocks into the terminal.

## Optional voice command installation

Voice packages are separate so the app can still run in gesture-only mode without microphone dependencies. This version uses Faster Whisper for speech transcription.

### Mac voice setup

With Homebrew installed, run:

```bash
brew install portaudio flac
source .venv/bin/activate
python -m pip install -r requirements-voice.txt
python -m pip install faster-whisper==1.2.1 SpeechRecognition==3.14.3 PyAudio==0.2.14
python main.py --voice
```

If Homebrew is missing, follow the official instructions at [brew.sh](https://brew.sh/). Allow microphone access in System Settings > Privacy & Security > Microphone.

### Windows voice setup

After completing the Windows installation above, run these commands in PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-voice.txt
python -m pip install faster-whisper==1.2.1 SpeechRecognition==3.14.3 PyAudio==0.2.14
python main.py --voice
```

Windows users with the supported 64-bit Python version do not need Homebrew or a separate PortAudio installation because PyAudio provides a precompiled Windows package. Enable microphone and desktop app access under Settings > Privacy & security > Microphone (Windows 10: Settings > Privacy > Microphone).

If activation is blocked, replace `python` in the installation and run commands with `.\.venv\Scripts\python.exe`.

The explicit package installation above also ensures Faster Whisper is installed if your copy of `requirements-voice.txt` is older. If the file is missing, use the explicit package command after installing the base requirements.

### Using voice commands

Internet access is needed to install the packages and download the Whisper model the first time. Once the model is downloaded and cached, Faster Whisper can transcribe speech locally without an internet connection or API key. The voice recognition process runs separately from the webcam loop.

Voice is off by default. Start with `python main.py --voice` or press `V` inside the app to turn it on. Wait for the microphone/model to finish starting and for the voice status to show that it is listening. Speak one command at a time, pause, and check the **Heard** line and the on-screen result. Press `V` again to turn voice off and return to gesture tool selection. Use `python main.py --camera 1 --voice` if another camera is needed.

## Voice commands

| **Say**                | **Result**                                               |
| ---------------------- | -------------------------------------------------------- |
| "Change color to blue" | Select blue pen ink. Also accepts white, green, or pink. |
| "Highlight mode"       | Keep the highlighter selected while your finger moves.   |
| "Drawing mode"         | Return to the regular pen.                               |
| "Eraser mode"          | Point to erase with the selected eraser.                 |
| "Gesture mode"         | Restore the original gesture-based tool selection.       |
| "Clear screen"         | Pause drawing and display a confirmation prompt.         |
| "Confirm clear"        | Clear everything if a request is still pending.          |
| "Cancel"               | Cancel the clear request.                                |

"Color blue", "change colour to blue", "pen mode", "highlighter mode", and "clear board" are also accepted. An optional "Canvas" prefix is accepted, such as "Canvas, highlight mode". Give one command at a time; unsupported colors and unrelated conversation do not match the command parser.

A clear request expires after **10 seconds** unless you say "confirm clear". Wait for the prompt before speaking the confirmation. Saying another supported command cancels the request. Escape also cancels while the prompt is visible. There is no undo, so save important drawings first.

### How voice and gestures work together

Voice changes the selected tool, not the cursor position. After "highlight mode", point with your index finger or raise index and middle fingers to highlight. Changing between those two finger poses does **not** switch back to the pen. Make a fist or move your hand out of view to pause. "Drawing mode" selects the pen again. An open palm still temporarily wipes, and two palms can still clear. The toolbar shows both the selected tool and current action.

Color commands change pen ink only. The highlighter stays yellow, so changing pen color while highlighting does not turn off highlighting. Press `G` or say "gesture mode" to restore the original tool gestures. Turning the microphone off also resets the selected voice tool in the current version. `G` is available even without voice input.

## Gesture controls

Keep your palm facing the camera and fingers mostly upright. Fold unused fingers. Follow the on-screen gesture hints, including the thumb-up and two-hand frame controls.

| **Action in gesture mode** | **Gesture**                                           |
| -------------------------- | ----------------------------------------------------- |
| Draw                       | Point with your index finger (see the on-screen two-finger draw hint). |
| Highlight                  | Raise index and middle (see the on-screen three-finger highlight hint). |
| Area erase                 | Open one palm and move it across the marks.           |
| Clear entire board         | Hold both open palms in view for two seconds.         |
| Pause                      | Make a fist or move your hands out of view.           |
| Select pen color           | Hold a thumbs-up, lower the thumb, then hold 1–4 fingers to choose a color. |
| Create text box            | Make a square frame using both hands and hold until the progress bar completes. |
| Move an object             | Hover over a drawing, shape or text box, pinch thumb and index finger, and hold until selected; move your hand and release the pinch to drop it. |

Color choices are 1 = white, 2 = green, 3 = blue, and 4 = pink. Lower your fingers after selection to return to drawing.

The area eraser follows your palm and removes ink and highlights in a wide band along its path. It does not delete the entire horizontal row. In voice-selected eraser mode, pointing instead uses the fingertip to position the eraser.

Two-palm clear displays progress and fires once per hold. Release the gesture before clearing again. Gesture filtering tolerates a few uncertain frames, so releasing may take a few frames to register. Voice clearing uses its separate spoken confirmation instead of the two-palm hold.

## Canvas and tools

- The canvas starts black. A small live-camera preview helps position your hands.
- `B` switches between the blackboard and camera background without removing art.
- Highlights are yellow, 30 pixels wide, and about 35% opaque. Overlap does not continually darken them. Their layer is above pen ink, even ink drawn later.
- The eraser has a 50-pixel radius. Pen width can be adjusted from 2 to 25 pixels.
- Keep the drawing cursor below the toolbar by at least 50 pixels and above the footer by at least 50 pixels. Toolbars, voice feedback, and preview are UI overlays.
- Automatic shapes attempt to replace roughly closed circles, rectangles, and triangles with cleaner outlines when a stroke ends. `T` toggles this. Turn it off for freehand writing. Recognition is heuristic and can mistake drawings.
- `[` makes smoothing more responsive; `]` makes it steadier with more lag.
- `S` saves a PNG in `saved_drawings` next to the code. It includes artwork and the selected background, without toolbars, preview, cursor, or voice feedback.

## Text boxes and moving objects

- Use both hands to form a square frame to create a text box.
- Click inside the text box to type or edit text. Drag a corner with the mouse to resize it.
- Select a text box and press `Delete` or `Backspace` to remove it when not editing text.
- Hover over a drawing, automatic shape or text box and pinch your thumb and index finger to select it. Wait for the selection progress to finish, move the object with your hand, and release the pinch to place it.

## PDF and image annotation

This feature lets users, such as teachers, open existing documents and draw or highlight directly on them. It requires Pillow and `pypdfium2`, installed in the setup steps above.

| **Toolbar control** | **Action** |
| --- | --- |
| Open PDF / Image | Import a PDF or an image as the canvas background. |
| Previous / Next | Navigate between PDF pages. Annotations are retained separately for each page while the document is open. |
| Whiteboard | Close the document and return to the whiteboard. Export important annotations before closing. |
| Export PDF | Save the annotated document as a new PDF. |
| − / + (zoom toolbar) | Zoom out or in, from 100% to 300%. |
| Fit page | Reset the view to fit the page. |
| Pan | Enable mouse click-and-drag navigation of a zoomed page. Turn Pan off to annotate again. |

Zoom changes the view without changing the underlying drawing or document coordinates. The webcam preview stays fixed. The `S` shortcut saves a PNG snapshot, while Export PDF saves the annotated document. Zoom and document controls are operated through the toolbar, not voice commands.

## Keyboard shortcuts

Click the app window first.

| **Key**               | **Action**                                              |
| --------------------- | ------------------------------------------------------- |
| `V`                   | Enable/disable microphone commands.                     |
| `G`                   | Return to gesture tool selection.                       |
| `B`                   | Toggle background.                                      |
| `S`                   | Save PNG.                                               |
| `1` / `2` / `3` / `4` | White / green / blue / pink pen.                        |
| `+` / `-`             | Adjust pen width.                                       |
| `[` / `]`             | Adjust smoothing.                                       |
| `T`                   | Toggle automatic shapes.                                |
| `M`                   | Toggle webcam background blur.                          |
| `Delete` / `Backspace` | Remove a selected text box when not editing text.       |
| `D`                   | Toggle raw/smoothed trails and performance information. |
| `Q` / Escape          | Quit; Escape cancels a pending clear first.             |

## Microphone troubleshooting

If voice setup fails, the window shows a status and prints details in Terminal; the painting app remains usable. Install the voice requirements in the same activated environment. On Mac, if PyAudio compilation fails, check that PortAudio is installed and that Homebrew and Python use the same processor architecture. On Windows, verify that you are using 64-bit Python 3.12 and that pip is up to date so it can install the precompiled PyAudio wheel. If Whisper fails to start, check the terminal output, the installed packages, and internet access for the initial model download.

List microphones with:

```bash
python voice_commands.py --list-microphones
```

Choose a listed input device, for example index 2:

```bash
python main.py --voice --microphone 2
```

Speak clearly, reduce background noise, and wait for **Listening**. Speech recognition can mishear commands. The first Whisper model download may fail if internet access is unavailable. Press `V` to turn voice off, and `G` to return to gesture tool selection. If restarting the microphone reports it is stopping, wait a few seconds and retry.

## Files and tests

- `main.py`: webcam loop, interface, keyboard/voice actions, gesture integration.
- `voice_commands.py`: phrase parser, selected-tool rules, clear confirmation, and optional microphone worker.
- `gestures.py`: landmark-based gestures, filtering, hand choice, clear timer, color and text box gestures.
- `drawing.py`: persistent layers, smoothing, shapes, erasing, image export.
- `movable.py`: movable drawings, object selection and pinch-to-move controls.
- `hand_tracking.py`: existing MediaPipe tracker and original standalone demo.
- `handTracking.py`: compatibility import.
- `requirements.txt`: original pinned drawing/tracking packages.
- `requirements-voice.txt`: optional microphone dependencies; this version also needs Faster Whisper (see voice setup).
- `tests/test_voice.py`: parser, mode persistence, confirmation timing, stale response rejection, optional dependency handling, and app integration tests.

Run checks from the project folder:

```bash
python -m unittest discover -s tests -v
```

The voice/control tests do not need a physical microphone, internet, or MediaPipe. They use the installed drawing dependencies. The tests simulate recognized text; they do not measure speech recognition accuracy. The actual webcam and microphone must be checked on the target Mac or Windows computer. The standalone hand tracker still runs with `python hand_tracking.py`.

## Changes in this update

Added optional voice commands for pen colors, drawing/highlighter/eraser selection, and clearing with confirmation. Voice-selected tools persist across finger-pose changes. Added microphone status, recognized-text feedback, voice fallback controls, voice tests, and current setup documentation. Corrected `.gitignore` and removed archive metadata. Retained the supplied smoothing, automatic shapes, and tracker. Added thumbs-up color selection, two-hand text box creation, pinch-to-move controls, PDF/image import, page navigation, document export, zoom and pan. Updated the voice setup for Faster Whisper and included installation instructions for both Mac and Windows.

## Sources and limitations

[https://www.youtube.com/watch?v=NZde8Xt78Iw](https://www.youtube.com/watch?v=NZde8Xt78Iw)

MediaPipe reference: [https://github.com/google-ai-edge/mediapipe/blob/master/docs/solutions/hands.md](https://github.com/google-ai-edge/mediapipe/blob/master/docs/solutions/hands.md)

SpeechRecognition reference and microphone installation instructions: [https://github.com/Uberi/speech_recognition](https://github.com/Uberi/speech_recognition) [https://pypi.org/project/SpeechRecognition/3.14.3/](https://pypi.org/project/SpeechRecognition/3.14.3/)

Faster Whisper reference: [https://github.com/SYSTRAN/faster-whisper](https://github.com/SYSTRAN/faster-whisper)

PyAudio installation and Windows wheels: [https://pypi.org/project/PyAudio/0.2.14/](https://pypi.org/project/PyAudio/0.2.14/)

MediaPipe package compatibility: [https://pypi.org/project/mediapipe/0.10.21/](https://pypi.org/project/mediapipe/0.10.21/)

Good lighting and fully visible hands help tracking. Sideways or occluded hands can cause incorrect gestures. Smoothing trades responsiveness for steadiness. Voice requires an enabled microphone and a downloaded Whisper model. Shapes and speech can be wrong; test with your users before the final demonstration. This version does not add the full shapes palette from the wireframe, undo, or session recovery.
