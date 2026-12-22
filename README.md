# AutoReframer - Automatic Video Reframing with Active Speaker Detection

## Overview

AutoReframer is an intelligent video reframing tool that automatically crops and pans videos to follow the active speaker. It uses:
- **TalkNet** for active speaker detection (identifies who is speaking in the video)
- **InSightFace** for real-time face detection and tracking
- **Scene detection** to understand shot changes
- **Smooth camera panning** to keep the speaker in frame with smart cropping

This is useful for automatically refocusing video interviews, presentations, or multi-speaker content.

## Architecture

![AutoReframer Architecture](assets/AutoReframer_Architecture.png)

*AutoReframer uses a refined `TalkNet_ASD` pipeline as its processing core, then adds app orchestration, face-tracking/reframing logic, and Premiere XML export around it.*

## Setup

### 1. Create a Virtual Environment

```bash
# Create a new virtual environment
python -m venv venv

# Activate it
venv\Scripts\activate
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Install PyTorch (GPU Support)

The `requirements.txt` doesn't include PyTorch because GPU support requires a special installation. After setting up the venv and base requirements, install PyTorch with CUDA support:

```bash
pip install torch==2.8.0+cu129 torchvision==0.23.0+cu129 torchaudio==2.8.0+cu129 --extra-index-url https://download.pytorch.org/whl/cu129
```

**Note:** Replace `cu129` with your CUDA version if different. This assumes CUDA 12.9.

### 4. System Requirements

You need to have the following installed:

- **Python 3.13**

  This project was developed and tested using Python 3.13.7.
  Other 3.13.x versions are expected to work, but are not officially verified.

- **Visual Studio Build Tools** with:
  - ✅ Desktop Development with C++
  - ✅ MSVC 143 (VS 2022 C++ x64/x86 build tools)

  Required because some dependencies compile C/C++ extensions.

## Required Local Binaries and Models

Some large runtime files are intentionally not committed to this repository.

### InsightFace Model

This project uses InsightFace's `buffalo_l` model for face detection. The model files are not included in the repository because they are too large for GitHub.

Before running or packaging the app, download `buffalo_l` from the InsightFace release:

https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_l.zip

Extract it and place it in the project root so the repo contains:

```text
models/
  buffalo_l/
    det_10g.onnx
    1k3d68.onnx
    2d106det.onnx
    genderage.onnx
    w600k_r50.onnx
```

### FFmpeg

The app also expects an `ffmpeg` folder in the project root. It should contain both FFmpeg and FFprobe executables, matching the project layout:

```text
ffmpeg/
  ffmpeg.exe
  ffprobe.exe
```

Make sure both `models/buffalo_l` and `ffmpeg` exist before packaging or running the app, or before using the CLI.

## Dependencies Explained

Here's what each major package in `requirements.txt` does:

| Package | Purpose |
|---------|---------|
| `numpy` | Numerical computing foundation |
| `scipy` | Scientific computing (signal processing, interpolation) |
| `opencv-python` | Video and image processing |
| `Pillow` | Image manipulation |
| `python_speech_features` | Audio feature extraction (MFCC) for speech detection |
| `insightface` | Face detection and recognition (used for detecting faces in video) |
| `onnx` / `onnxruntime-gpu` | ONNX model runtime (enables GPU acceleration for face detection) |
| `scenedetect` | Automatically detects scene cuts in videos |
| `pandas` | Data processing |
| `matplotlib` | Visualization/plotting |
| `requests` | HTTP library (for downloading models) |
| `PySide6` | GUI framework for building the desktop application interface |
| `PyInstaller` | Packaging tool to convert the Python app into a standalone executable |

PyTorch (`torch`, `torchvision`, `torchaudio`) is **not in requirements.txt** because it requires GPU-specific installation via CUDA toolkit. See step 3 above.

## Running the Tool

The desktop app is the recommended primary workflow for most users because it provides the packaged UI, progress feedback, cancellation, and saved settings. The CLI remains available for scripting, automation, and direct batch jobs.

### Option 1: Process a Single Video

```bash
python -m TalkNet_ASD.talkNetAR --inputVideo "video-20s"
```

- Input video should be in the directory specified by the `--inputDir` flag (default: `inputs/`) as `video-20s.mp4` (or other format)
- In progress work will be saved to the directory specified by the `--outputDir` flag (default: `outputs/`) in the `pywork` folder
- Output will be saved to the specified output directory
- The tool automatically detects the video file extension

### Option 2: Batch Process All Videos From the CLI

```bash
python -m TalkNet_ASD.batchRunAR
```

- Processes all videos in the directory specified by the `--inputDir` flag (default: `inputs/`)
- Supports the same processing, ratio, and 1:1 and 4:5 override arguments as single-video CLI runs, applied to every video in the batch.
- Creates timestamped batch folders to group all outputs from a single batch run (can be changed by passing `--batchId`)
- Output will be saved to the batch folder in the directory specified by the `--outputDir` flag (default: `outputs/`)

## Command-Line Arguments

Run with `--help` to see all options:

```bash
python -m TalkNet_ASD.talkNetAR --help
```

### Key Arguments:

#### Input/Output
- `--inputVideo` - Video filename without extension (default: `video`)
- `--inputDir` - Directory containing videos (default: `inputs/`)
- `--outputDir` - Directory for outputs (default: `outputs/`)
- `--batchId` - Optional batch identifier to group outputs
- `--ffmpegPath` - Folder containing `ffmpeg.exe` and `ffprobe.exe` (default: `ffmpeg`)

#### Video Processing
- `--startSec` - Start time in seconds (default: 0)
- `--durationSec` - Duration to process in seconds (default: 0 = entire video)
- `--fps` - Frames per second for processing (default: 25)
- `--minShotDurationSec` - Minimum shot length in seconds; shorter shots are ignored/merged (default: 1.5)
- `--ratio` - Output aspect ratio: `9:16`, `1:1` or `4:5`. For several, pass a comma-separated list such as `9:16,4:5` (default: `9:16,1:1,4:5`)

#### Face Detection & Tracking
- `--faceDetDownscale` - Downscale factor before detection, 0.6 = faster but less accurate (default: 0.6)
- `--minFaceSizePx` - Minimum face size in pixels (default: 1)
- `--faceCropScale` - How much to expand face box for crop (default: 0.40)
- `--minTrackFrames` - Minimum consecutive frames to keep a face (default: 3)
- `--maxMissedDetSec` - Max gap before dropping face track in seconds (default: 5.0)
- `--minAvgFaceSizeRatio` - Minimum face size as a ratio of the average tracked face size (default: 0.65)
- `--faceEmbeddingSimThreshold` - Minimum cosine similarity used to connect detections when IOU tracking fails (default: 0.35)

#### Camera Panning (Reframing)
- `--panDeadzoneWidth` - Horizontal dead-zone where face can move without panning (0-1 relative to width, default: 0.125)
- `--panResponse` - Camera responsiveness (0-1, default: 0.95). Lower = smoother/slower, higher = quicker
- `--premiereMaxPixelError` - Max pixel deviation allowed in keyframes (default: 20)
- `--premiereEmaAlpha` - Smoothing for keyframes, lower = smoother (default: 0.08)

#### Resource Controls
- `--numWorkers` - Parallel workers used to extract video frames (default: 6)
- `--resourceMode` - Resource preset: `balanced`, `conservative`, or `performance` (default: `balanced`)
- `--minFreeRamGb` - Minimum free system RAM to keep available before heavy stages continue (default: 2.0)
- `--useGpuFaceDetection` / `--no-useGpuFaceDetection` - Use GPU for InsightFace detection when available (default: enabled)
- `--torchGpuMemoryFraction` - Target fraction of total GPU memory reserved for PyTorch; use 0 to disable the cap (default: 0.85)

#### Features and Debugging
- `--sceneFaces` / `--no-sceneFaces` - Fit all or most faces of a scene in the crop. If neither is passed, it is on for 1:1 and 4:5 and off for 9:16; passing a scene-face distance below also turns it on for 9:16
- `--sceneFaceMaxDistance` - Maximum face-group spread to try fitting in the crop, as a crop width ratio (default: 1.0)
- `--sceneFaceOutsideMaxDistance` - Maximum center spread for outside scene faces that spoke in the scene, as a crop width ratio (default: 1.0)
- `--debug` - Enable debug output mode
- `--blurCheck` - Enable CPBD blurriness detection (increases processing time and resource usage)

#### 1:1 Ratio Overrides

Used when more than one ratio is processed. If not set, the 1:1 ratio output will use the same values used to process the 9:16 ratio output, except `--panDeadzoneWidth1x1`, which defaults to 0.15 as in the app.

- `--premiereMaxPixelError1x1` - An override of the parameter `--premiereMaxPixelError` for the 1:1 ratio output
- `--premiereEmaAlpha1x1` - An override of the parameter `--premiereEmaAlpha` for the 1:1 ratio output
- `--panResponse1x1` - An override of the parameter `--panResponse` for the 1:1 ratio output
- `--panDeadzoneWidth1x1` - An override of the parameter `--panDeadzoneWidth` for the 1:1 ratio output (default: 0.15)
- `--minShotDurationSec1x1` - An override of the parameter `--minShotDurationSec` for the 1:1 ratio output
- `--sceneFaceMaxDistance1x1` - An override of the parameter `--sceneFaceMaxDistance` for the 1:1 ratio output
- `--sceneFaceOutsideMaxDistance1x1` - An override of the parameter `--sceneFaceOutsideMaxDistance` for the 1:1 ratio output

#### 4:5 Ratio Overrides

Used when more than one ratio is processed. If not set, the 4:5 ratio output will use the same values used to process the 9:16 ratio output, except `--panDeadzoneWidth4x5`, which defaults to 0.15 as in the app.

- `--premiereMaxPixelError4x5` - An override of the parameter `--premiereMaxPixelError` for the 4:5 ratio output
- `--premiereEmaAlpha4x5` - An override of the parameter `--premiereEmaAlpha` for the 4:5 ratio output
- `--panResponse4x5` - An override of the parameter `--panResponse` for the 4:5 ratio output
- `--panDeadzoneWidth4x5` - An override of the parameter `--panDeadzoneWidth` for the 4:5 ratio output (default: 0.15)
- `--minShotDurationSec4x5` - An override of the parameter `--minShotDurationSec` for the 4:5 ratio output
- `--sceneFaceMaxDistance4x5` - An override of the parameter `--sceneFaceMaxDistance` for the 4:5 ratio output
- `--sceneFaceOutsideMaxDistance4x5` - An override of the parameter `--sceneFaceOutsideMaxDistance` for the 4:5 ratio output

#### Other
- `--talknetModelPath` - Path to TalkNet model (default: `TalkNet_ASD/checkpoint/pretrain_TalkSet.model`)

### CLI Batch Arguments

`python -m TalkNet_ASD.batchRunAR` processes every file in `--inputDir` and forwards supported settings to single-video runs. It supports:

- Input/output: `--inputDir`, `--outputDir`, `--batchId`, `--talknetModelPath`, `--ffmpegPath`
- Video/reframing: `--ratio`, `--fps`, `--startSec`, `--durationSec`, `--minShotDurationSec`, `--panDeadzoneWidth`, `--panResponse`, `--premiereMaxPixelError`, `--premiereEmaAlpha`
- 1:1 overrides: `--premiereMaxPixelError1x1`, `--premiereEmaAlpha1x1`, `--panResponse1x1`, `--panDeadzoneWidth1x1`, `--minShotDurationSec1x1`, `--sceneFaceMaxDistance1x1`, `--sceneFaceOutsideMaxDistance1x1`
- 4:5 overrides: `--premiereMaxPixelError4x5`, `--premiereEmaAlpha4x5`, `--panResponse4x5`, `--panDeadzoneWidth4x5`, `--minShotDurationSec4x5`, `--sceneFaceMaxDistance4x5`, `--sceneFaceOutsideMaxDistance4x5`
- Face tracking: `--faceDetDownscale`, `--minFaceSizePx`, `--faceCropScale`, `--minTrackFrames`, `--maxMissedDetSec`, `--minAvgFaceSizeRatio`, `--faceEmbeddingSimThreshold`
- Resource controls: `--numWorkers`, `--resourceMode`, `--minFreeRamGb`, `--useGpuFaceDetection` / `--no-useGpuFaceDetection`, `--torchGpuMemoryFraction`
- Features: `--sceneFaces` / `--no-sceneFaces`, `--sceneFaceMaxDistance`, `--sceneFaceOutsideMaxDistance`, `--blurCheck`, `--debug`

CLI batch defaults are mostly pass-through defaults to `talkNetAR`; current explicit batch defaults are `--inputDir inputs`, `--outputDir outputs`, `--ratio 9:16,1:1,4:5`, `--numWorkers 6`, `--resourceMode balanced`, `--minFreeRamGb 2.0`, and GPU face detection enabled.

## Example Usage

### Single video with custom settings:
```bash
python -m TalkNet_ASD.talkNetAR --inputVideo "interview" --panResponse 0.8 --minShotDurationSec 2.0
```

### Process only the first 30 seconds:
```bash
python -m TalkNet_ASD.talkNetAR --inputVideo "interview" --startSec 0 --durationSec 30
```

### Scene-faces mode for all or most faces content:
```bash
python -m TalkNet_ASD.talkNetAR --inputVideo "conversation" --sceneFaces
```

### Batch process with custom output directory:
```bash
python -m TalkNet_ASD.batchRunAR --outputDir "D:/"
```

## Output

For each processed video, you'll get:
- **XML file** - Premiere Pro compatible keyframes used to recreate the reframing
- **Debug video (`*_debug.mp4`)** - Visual breakdown of decisions and tracking (only if `--debug` is enabled)
- **CSV logs (`pywork/*.csv`)** - Detailed debugging logs (only if `--debug` is enabled)
- **Debug run logs (`run_*.log` / `batch_run_*.log`)** - Console output mirrored to log files when `--debug` is enabled

## Running the Application (Development Mode)

To launch the application with the graphical user interface:

```bash
python -m app.main
```

The desktop app supports selecting one or more input videos. One selected video runs in single mode; multiple selected videos run as a batch with a timestamped batch ID unless you enter a custom one.

### App Parameters

The app stores its settings in `%USERPROFILE%\TalkNetUI\params.json` and exposes these parameters:

- Input/output: selected input video paths, output directory (default: `outputs`), optional batch ID
- Video processing: FPS 25, start 0 sec, duration 0 sec, minimum shot duration 1.5 sec
- Reframing: pan deadzone width 0.125, pan response 0.95, face crop scale 0.4, Premiere max pixel error 20, Premiere EMA alpha 0.08
- Face detection/tracking: face detection downscale 0.6, minimum face size 1 px, minimum average face size ratio 0.65, face embedding similarity threshold 0.35, minimum track frames 3, maximum missed detection 5.0 sec
- Resource controls: workers 6, resource mode `balanced`, minimum free RAM 2.0 GB, GPU face detection enabled, PyTorch GPU memory fraction 0.85
- Output ratios: 9:16, 1:1 and 4:5 are all on by default, and a saved `ratio` that is not a valid comma-separated list goes back to that default; 9:16 scene faces off by default, 1:1 and 4:5 scene faces on by default; all scene face distances default to 1.0
- 1:1 overrides: pan deadzone override enabled at 0.15 by default; pan response, Premiere max pixel error, Premiere EMA alpha, and minimum shot duration overrides are available but disabled by default
- 4:5 overrides: same options and defaults as the 1:1 overrides
- Diagnostics: blur check disabled, debug disabled

The CLI uses the same processing defaults as the app, but it does not read `params.json`, so settings changed in the app must also be passed to the CLI.

Unlike the CLI, the app uses bundled resource paths for FFmpeg and the TalkNet model instead of exposing `ffmpegPath` or `talknetModelPath` fields.

## Packaging with PyInstaller

To package the application into a single executable (`.exe`) with the user interface:

```bash
pyinstaller --clean AutoReframer.spec
```

To package the application into an executable (`.exe`) with the user interface and a dependencies folder:

```bash
pyinstaller --clean AutoReframer_dir.spec
```

## Troubleshooting

- **"Model not found"** - Ensure `TalkNet_ASD/checkpoint/pretrain_TalkSet.model` exists
- **CUDA errors** - Check that PyTorch GPU installation matches your CUDA version
- **Face detection issues** - Try lowering `--faceDetDownscale` (e.g., 0.5) for better accuracy
- **Missing C++ build tools** - Install Visual Studio Build Tools (Windows)
