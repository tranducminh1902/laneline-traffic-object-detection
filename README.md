# Lane Line and Traffic Object Detection

Real-time driving-scene demo that runs three models on every frame of a video, stream or webcam:

1. **Lane and drivable-area segmentation** (PyTorch) draws lane lines and the drivable area.
2. **Object detection** (YOLOv5, custom-trained weights) finds vehicles, pedestrians, riders, traffic lights and traffic signs (13 classes, listed in `models/uc_data.yaml`).
3. **Traffic sign classification** (Keras/TensorFlow) classifies each detected sign crop and keeps a running list of recognized signs on screen.

Graduation project of the CoderSchool Machine Learning Engineer Bootcamp (ranked top 3).

## Credit

The `lib/` package, `hubconf.py` and the `End-to-end.pth` lane/drivable-area model come from the open-source [YOLOP](https://github.com/hustvl/YOLOP) project (MIT license). This repository adds the custom YOLOv5 detector, the traffic sign classifier and the combined demo script.

## How it works

| Stage | Model | Framework | File |
| --- | --- | --- | --- |
| Lane and drivable area | YOLOP segmentation network, FP16 on GPU | PyTorch | `weights/End-to-end.pth` |
| Object detection | YOLOv5 custom model | PyTorch Hub (`ultralytics/yolov5`) | `best_test.pt` |
| Sign classification | CNN on 50x50 crops | Keras | `weight_281021_2.h5` |

Lane masks are cropped, upsampled, reduced with argmax, cleaned with a morphological opening and drawn on the frame. When the detector reports the traffic-sign class, that region is cropped, resized to 50x50 and classified.

## Setup

```bash
git clone https://github.com/tranducminh1902/laneline-traffic-object-detection.git
cd laneline-traffic-object-detection
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

The first run downloads the YOLOv5 code through PyTorch Hub, so it needs internet access.

## Run

```bash
# video file on GPU
python main_test.py --weights weights/End-to-end.pth --source path/to/video.mp4 --device 0

# webcam on CPU
python main_test.py --weights weights/End-to-end.pth --source 0 --device cpu
```

Press `q` to quit.

| Option | Default | Meaning |
| --- | --- | --- |
| `--weights` | `weights/End-to-end.pth` | Lane model checkpoint |
| `--source` | `inference/videos` | File, folder, stream or webcam index |
| `--img-size` | 640 | Inference size |
| `--conf-thres` | 0.4 | Detection confidence threshold |
| `--iou-thres` | 0.5 | NMS IoU threshold |
| `--device` | `cpu` | `cpu` or a CUDA index |

## Known limitations

- Quitting with `q` can end with an uncaught `StopIteration` traceback.
- Video saving is commented out; `--save-dir` is cleared but nothing is written to it.
- No quantitative evaluation is included yet (frame rate, detection mAP, sign classifier accuracy).

## License

MIT, see `LICENSE`. YOLOP-derived code is also MIT licensed by its authors.
