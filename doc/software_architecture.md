# Software architecture

## Feature overview

Bigote reads webcam frames, runs MediaPipe Face Landmarker in video mode, and
uses the nose, upper lip, and mouth-corner landmarks to place a transparent
mustache. The classic overlay is scaled to 130% of the mouth width and the
handlebar to 150%; both are rotated to follow the mouth-corner line and
alpha-blended between the nose and upper lip. Frames without a face are
displayed unchanged. The application locates faces only; it does not identify
people.
Eye-center landmarks also position and rotate an optional transparent novelty
glasses, eyebrows, and nose overlay, scaled to 2.4 times the eye-center
distance. The glasses are initially hidden. Pressing `G` cycles independently
through off, glasses with nose, glasses without nose, sunglasses, and off.

## Runtime flow

The entry point validates the model and mustache assets, then creates the
landmarker and starts webcam capture. Each captured BGR frame is converted to
RGB for MediaPipe. If facial landmarks are returned, the overlay module
transforms and composites the PNG; otherwise the original frame continues to
the display window. Pressing `M` cycles the classic and handlebar overlays;
`G` cycles glasses styles, and `Q` releases camera/window resources and exits.
Pressing `S` saves the displayed frame as a JPEG named
`bigote-yymmdd-hhmmss.jpg` in the current working directory. Existing files are
not overwritten; save failures are logged.

```mermaid
flowchart TD
    A[Start: python -m bigote] --> B[Parse CLI options]
    B --> C{Model and PNG available?}
    C -- No --> D[Report actionable error and exit]
    C -- Yes --> E[Create Face Landmarker]
    E --> F[Open webcam with OpenCV]
    F --> G[Read BGR frame]
    G --> H[Detect face landmarks]
    H --> I{Face found?}
    I -- No --> J[Keep frame unchanged]
    I -- Yes --> K{Glasses enabled?}
    K -- Yes --> L[Scale, rotate and blend glasses over eyes]
    K -- No --> Q[Skip glasses overlay]
    L --> R[Scale, rotate and blend mustache below nose]
    Q --> R
    J --> M[Display frame]
    R --> M
    M --> N{Key pressed?}
    N -- M --> P[Select next mustache style]
    P --> G
    N -- G --> T[Cycle glasses: off / nose / no nose / sunglasses]
    T --> G
    N -- S --> S[Save displayed frame as JPEG]
    S --> G
    N -- Q --> O[Release camera and close window]
    N -- Other --> G
```

## Application state

```mermaid
stateDiagram-v2
    [*] --> Validating
    Validating --> Ready: assets valid
    Validating --> Failed: missing or invalid asset
    Ready --> Capturing: webcam opened
    Ready --> Failed: webcam unavailable
    Capturing --> Capturing: frame has no face / display unchanged
    Capturing --> Capturing: face found / overlay displayed
    Capturing --> Capturing: M pressed / next mustache style selected
    Capturing --> Capturing: G pressed / next glasses style or off
    Capturing --> Capturing: S pressed / displayed frame saved
    Capturing --> Stopping: Q pressed or capture fails
    Stopping --> [*]: camera released and windows closed
    Failed --> [*]
```

## Object message exchange

```mermaid
sequenceDiagram
    actor User
    participant Main as __main__
    participant Camera
    participant Landmarker
    participant Overlay
    participant OpenCV
    User->>Main: Start application
    Main->>Overlay: load_mustache(mustaches and glasses)
    Main->>Landmarker: create_face_landmarker(model_path)
    Main->>Camera: run_camera(landmarker, mustache styles, glasses, 0)
    Camera->>OpenCV: VideoCapture(0)
    loop Until Q is pressed
        Camera->>OpenCV: read()
        Camera->>Landmarker: detect_face_landmarks(frame, timestamp)
        Landmarker-->>Camera: FaceLandmarks or None
        alt A face was detected
            opt Glasses enabled
                Camera->>Overlay: apply_glasses(frame, glasses, landmarks)
                Overlay-->>Camera: frame with glasses
            end
            Camera->>Overlay: apply_mustache(frame, png, landmarks)
            Overlay-->>Camera: composited frame
        else No face
            Camera->>Camera: Keep original frame
        end
        Camera->>OpenCV: imshow(frame)
        User->>Camera: Press M to select next style
        User->>Camera: Press G to cycle glasses styles and off
        User->>Camera: Press S to save displayed frame
        Camera->>OpenCV: Encode displayed frame as JPEG
    end
    Camera->>OpenCV: release() and destroyAllWindows()
```

## Module dependencies

```mermaid
flowchart LR
    Entry[bigote.__main__] --> Camera[bigote.camera]
    Entry --> Landmarker[bigote.landmarker]
    Entry --> Overlay[bigote.overlay]
    Camera --> Landmarker
    Camera --> Overlay
    Landmarker --> MediaPipe[MediaPipe Tasks]
    Landmarker --> OpenCV[OpenCV]
    Overlay --> OpenCV
    Overlay --> NumPy[NumPy]
    Camera --> OpenCV
```

Each module has one primary responsibility: the entry point orchestrates,
camera handles capture and display, landmarker converts detections to pixel
coordinates, and overlay handles PNG processing and compositing.

## Class diagram

```mermaid
classDiagram
    class FaceLandmarks {
        +Point nose
        +Point upper_lip
        +Point left_mouth
        +Point right_mouth
        +Point left_eye
        +Point right_eye
    }
    class Main {
        +main(arguments) int
        -_parse_arguments(arguments) Namespace
    }
    class Camera {
        +run_camera(landmarker, mustache_styles, glasses, camera_index) None
    }
    class LandmarkerFunctions {
        +create_face_landmarker(model_path) FaceLandmarker
        +detect_face_landmarks(landmarker, frame, timestamp_ms) FaceLandmarks
    }
    class OverlayFunctions {
        +load_mustache(path) BGRAImage
        +apply_mustache(frame, mustache, landmarks) BGRImage
        +apply_glasses(frame, glasses, landmarks) BGRImage
    }
    LandmarkerFunctions --> FaceLandmarks
    Camera --> LandmarkerFunctions
    Camera --> OverlayFunctions
    Main --> Camera
```

## Deployment diagram

```mermaid
flowchart TB
    subgraph LocalMachine["User workstation"]
        User[User]
        Python[Python 3.10+ runtime]
        App[Bigote package]
        CameraDevice[Webcam]
        Display[OpenCV preview window]
        Model[(models/face_landmarker.task)]
        Asset[(Packaged overlay PNGs)]
        User --> Python
        Python --> App
        App --> Model
        App --> Asset
        App --> CameraDevice
        CameraDevice --> App
        App --> Display
    end
    MediaPipe[MediaPipe Tasks runtime]
    OpenCV[OpenCV runtime]
    App --> MediaPipe
    App --> OpenCV
```
