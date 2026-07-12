# Face Mask Detection System (AI/ML)

A complete, ready-to-run pipeline for detecting whether a person is wearing
a face mask, in real time from a webcam or from a static image. It uses:

- **Face detection**: OpenCV's pretrained DNN face detector (Caffe SSD ResNet-10)
  — already included in `face_detector/`, no download needed.
- **Mask classification**: A MobileNetV2-based CNN, fine-tuned with transfer
  learning on a labeled "with_mask / without_mask" dataset.

## Project structure

```
face_mask_detection/
├── dataset/
│   ├── with_mask/          # put "with mask" training images here
│   └── without_mask/       # put "without mask" training images here
├── face_detector/
│   ├── deploy.prototxt                          # already included
│   └── res10_300x300_ssd_iter_140000.caffemodel # already included
├── examples/                # put test images here (optional)
├── train_mask_detector.py   # trains the mask classifier
├── detect_mask_image.py     # runs detection on a single image
├── detect_mask_video.py     # runs detection on a live webcam feed
├── requirements.txt
└── README.md
```

## 1. Setup

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## 2. Get a dataset

The `face_detector/` model (for finding faces in an image) is already
included and ready to use. You still need labeled images to train the
mask/no-mask **classifier**.

Recommended public datasets (search on Kaggle):
- "Face Mask Detection Dataset" (Ashish Jangra) — ~12k images, already split
  into `with_mask` / `without_mask`.
- "Face Mask ~12K Images Dataset"

Download either one and copy the images into:
```
dataset/with_mask/
dataset/without_mask/
```
(Just images with masks in one folder, images without masks in the other —
filenames don't matter.)

## 3. Train the classifier

```bash
python train_mask_detector.py --dataset dataset --model mask_detector.h5 --epochs 20
```

This will:
1. Load and preprocess every image (resize to 224x224, MobileNetV2 preprocessing)
2. Split into 80% train / 20% test
3. Apply data augmentation (rotation, zoom, shifts, flips)
4. Fine-tune a MobileNetV2 head (base frozen) for the given number of epochs
5. Print a classification report (precision/recall/F1)
6. Save the trained model to `mask_detector.h5`
7. Save an accuracy/loss plot to `training_plot.png`

Useful flags: `--epochs`, `--batch-size`, `--lr`.

## 4. Run detection

**On an image:**
```bash
python detect_mask_image.py --image examples/example_01.jpg --model mask_detector.h5
```
Saves an annotated copy to `output.jpg` (green box = mask, red box = no mask).

**On a live webcam feed:**
```bash
python detect_mask_video.py --model mask_detector.h5
```
Press `q` to quit the window.

## How it works

1. **Face detection** — Each frame is passed through the OpenCV DNN face
   detector (`cv2.dnn.readNet`), which returns bounding boxes + confidence
   scores for every face found.
2. **Preprocessing** — Each detected face is cropped, resized to 224x224,
   converted to RGB, and run through MobileNetV2's `preprocess_input`.
3. **Classification** — The cropped, preprocessed face is passed to the
   trained mask classifier, which outputs `[P(mask), P(no_mask)]`.
4. **Annotation** — A bounding box and label ("Mask"/"No Mask" + confidence
   %) is drawn on the frame; green for mask, red for no mask.

## Tips for better accuracy

- Use at least 1,000+ images per class; more (5k–10k) is better.
- Make sure the dataset covers different angles, lighting, mask colors,
  and skin tones so the model generalizes well.
- If you have a GPU, training will be much faster (`pip install
  tensorflow` will use GPU automatically if CUDA/cuDNN are set up).
- If accuracy plateaus, try unfreezing the last few MobileNetV2 layers
  and fine-tuning with a lower learning rate (e.g. 1e-5) for a few more
  epochs.
- Increase `--epochs` if the accuracy/loss curves in `training_plot.png`
  are still improving at the end of training.

## Troubleshooting

- **`cv2.error` about empty face_detector files** — make sure
  `face_detector/deploy.prototxt` and
  `face_detector/res10_300x300_ssd_iter_140000.caffemodel` both exist
  (they're included in this project already).
- **Webcam doesn't open** — try changing `VideoStream(src=0)` to `src=1`
  in `detect_mask_video.py`, or grant camera permissions to your terminal/IDE.
- **`FileNotFoundError` during training** — double check images are
  actually placed inside `dataset/with_mask/` and `dataset/without_mask/`.
