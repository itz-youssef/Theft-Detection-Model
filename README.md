# Behavioral Vision | Retail Object Interaction Analysis

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white) ![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white) ![OpenCV](https://img.shields.io/badge/OpenCV-5C3EE8?logo=opencv&logoColor=white)

An experimental computer vision pipeline exploring how body motion, object visibility, spatial relationships and temporal signals can be combined to flag events for review in retail footage.

## Architecture

```mermaid
flowchart TD
 V[Video frames] --> P[YOLO11 pose]
 V --> S[YOLO11 segmentation]
 V --> O[YOLO11 object detection / optional SAHI]
 P --> F[Skeletal feature extraction]
 S --> R[Person appearance and association]
 O --> T[Object state tracking]
 R --> F
 T --> F
 F --> H[Rule-based risk]
 F --> L[Prototype temporal LSTM]
 H --> A[Annotated video and review events]
 L --> A
```

| Component | Implementation |
|---|---|
| Perception | YOLO11x detection, pose and segmentation |
| Identity association | ResNet18 pretrained appearance features, color histograms and lost-track memory |
| Motion analysis | Joint angles, wrist motion, relative distances, rolling histories |
| Object interaction | Track visibility and spatial proximity, optional SAHI for small objects |
| Temporal network | Two-layer LSTM with attention in [model.py](model.py) |

## Run

```bash
pip install ultralytics opencv-python torch torchvision numpy scipy supervision
# Optional: pip install sahi
python -c "from pipeline import TheftDetectionPipeline; TheftDetectionPipeline('test_video.f137.mp4').run()"
```

The script's default path is machine-specific; the command above uses an included video. Model weights may download on first use. Press Q to quit.

## Training status and responsible use

The YOLO and ResNet models use pretrained weights. The LSTM architecture is present, but the committed pipeline instantiates it without loading a trained checkpoint; its score is not a validated learned theft probability. No calibrated evaluation or runtime FPS benchmark is provided. Neither object disappearance nor body motion establishes theft or intent, and even the application's alert labels require human interpretation. Use only authorized footage and never use this prototype to make automated accusations.

See [pipeline.py](pipeline.py) for the end-to-end implementation and [LICENSE](LICENSE) for the license.
