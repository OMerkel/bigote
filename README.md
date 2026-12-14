# Bigote

Bigote adds a transparent mustache to faces in a live cam preview. It
detects facial landmarks, not a person's identity. When a frame has no
detected face, it is displayed without modification.

## Features

- Captures camera frames with OpenCV (camera index `0` by default).
- Uses MediaPipe Face Landmarker to locate the nose, upper lip, and mouth
  corners.
- Scales the PNG mustache slightly wider than the mouth and rotates it to
  follow the mouth-corner angle.
- Switches live between classic and curled handlebar mustache styles.
- Toggles novelty glasses, eyebrows, and a nose aligned to the eyes.
- Saves the current preview frame as a JPEG screenshot.
- Alpha-blends the overlay and displays the result in an OpenCV window.

## Requirements and setup

- Python 3.10 or newer
- A camera and permission to access it
- The MediaPipe Face Landmarker task model

Install the application and its runtime dependencies with uv:

```text
uv sync
```

Download the official Face Landmarker model into `models\face_landmarker.task`:

```powershell
New-Item -ItemType Directory -Force models | Out-Null
$modelUrl = "https://storage.googleapis.com/" +
  "mediapipe-models/face_landmarker/face_landmarker/float16/1/" +
  "face_landmarker.task"
Invoke-WebRequest `
  -Uri $modelUrl `
  -OutFile "models\face_landmarker.task"
```

The model is not committed to this repository. A different model location can
be supplied with `--model`.

## Usage

From the repository root, start the webcam preview:

```text
uv run python -m bigote
```

The handlebar style is selected by default. Press `M` in the preview window to
cycle between the handlebar and classic styles. Press `G` to cycle glasses:
off, with nose, without nose, sunglasses, then off again. Press `S` to save
and `Q` to
quit. Screenshots are saved in the current working directory as
`bigote-yymmdd-hhmmss.jpg` using local time. If a file with that name already
exists, it is not overwritten; an error is reported instead. Options:

```text
uv run python -m bigote --model path\to\face_landmarker.task
uv run python -m bigote --mustache path\to\transparent_mustache.png
uv run python -m bigote --handlebar path\to\handlebar_mustache.png
uv run python -m bigote --camera-index 1
```

The bundled classic and handlebar styles are
`bigote\assets\mustache.png` and `bigote\assets\mustache_handlebar.png`. A
replacement image must be a PNG with an alpha channel.

## Development

Install optional Python linters and type checkers with:

```text
uv sync --extra dev
```

Useful checks:

```text
uv run --extra dev ruff check .
uv run --extra dev ruff format --check .
uv run --extra dev mypy bigote tests
uv run --extra dev pylint bigote tests
uv run --extra dev flake8 bigote tests
npm run lint:md
```

Run the focused tests with:

```text
uv run python -m unittest discover -s tests
```

## Repository structure

```text
bigote/
  __main__.py       CLI entry point and orchestration
  camera.py         Webcam capture and preview lifecycle
  landmarker.py     MediaPipe setup and landmark extraction
  overlay.py        PNG loading, alignment, and alpha compositing
  assets/           Bundled mustache and novelty glasses images
doc/
  software_architecture.md
models/             Locally downloaded Face Landmarker model (not committed)
tests/              Focused overlay tests
```
