"""
train_mask_detector.py
----------------------
Trains a face-mask classifier (with_mask / without_mask) using transfer
learning on top of MobileNetV2.

Expected dataset layout (already created for you under ./dataset):

    dataset/
        with_mask/
            img1.jpg
            img2.jpg
            ...
        without_mask/
            img1.jpg
            img2.jpg
            ...

Download a labeled dataset (e.g. the "Face Mask Detection" dataset on
Kaggle by Ashish Jangra / Prajna Bhandary) and drop the images into the
two folders above, then run:

    python train_mask_detector.py --dataset dataset --model mask_detector.h5

Outputs:
    mask_detector.h5        -> trained Keras model
    training_plot.png       -> accuracy / loss curves
"""

import argparse
import os

import matplotlib
matplotlib.use("Agg")  # allow running on machines without a display
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelBinarizer
from tensorflow.keras.applications.mobilenet_v2 import (MobileNetV2,
                                                          preprocess_input)
from tensorflow.keras.layers import (AveragePooling2D, Dense, Dropout,
                                      Flatten, Input)
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.preprocessing.image import (ImageDataGenerator,
                                                    img_to_array, load_img)
from tensorflow.keras.utils import to_categorical


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("-d", "--dataset", default="dataset",
                    help="path to input dataset (with_mask/ and without_mask/ subfolders)")
    ap.add_argument("-p", "--plot", type=str, default="training_plot.png",
                    help="path to output accuracy/loss plot")
    ap.add_argument("-m", "--model", type=str, default="mask_detector.h5",
                    help="path to output trained model")
    ap.add_argument("-e", "--epochs", type=int, default=20,
                    help="number of training epochs")
    ap.add_argument("-b", "--batch-size", type=int, default=32,
                    help="batch size for training")
    ap.add_argument("-l", "--lr", type=float, default=1e-4,
                    help="initial learning rate")
    return ap.parse_args()


def load_dataset(dataset_path):
    print("[INFO] loading images...")
    categories = ["with_mask", "without_mask"]
    data, labels = [], []

    for category in categories:
        cat_path = os.path.join(dataset_path, category)
        if not os.path.isdir(cat_path):
            raise FileNotFoundError(
                f"Expected folder '{cat_path}' not found. "
                f"Create dataset/with_mask and dataset/without_mask and add images."
            )
        for filename in os.listdir(cat_path):
            if not filename.lower().endswith((".jpg", ".jpeg", ".png")):
                continue
            img_path = os.path.join(cat_path, filename)
            image = load_img(img_path, target_size=(224, 224))
            image = img_to_array(image)
            image = preprocess_input(image)
            data.append(image)
            labels.append(category)

    if len(data) == 0:
        raise RuntimeError(
            "No images found. Please populate dataset/with_mask and "
            "dataset/without_mask with training images before running this script."
        )

    return np.array(data, dtype="float32"), np.array(labels)


def build_model(learning_rate, num_epochs):
    # Load MobileNetV2, drop the top FC layer, freeze the base
    base_model = MobileNetV2(weights="imagenet", include_top=False,
                              input_tensor=Input(shape=(224, 224, 3)))

    head_model = base_model.output
    head_model = AveragePooling2D(pool_size=(7, 7))(head_model)
    head_model = Flatten(name="flatten")(head_model)
    head_model = Dense(128, activation="relu")(head_model)
    head_model = Dropout(0.5)(head_model)
    head_model = Dense(2, activation="softmax")(head_model)

    model = Model(inputs=base_model.input, outputs=head_model)

    # Freeze the base MobileNetV2 layers so they are not updated during
    # the first round of training
    for layer in base_model.layers:
        layer.trainable = False

    opt = Adam(learning_rate=learning_rate, decay=learning_rate / num_epochs)
    model.compile(loss="binary_crossentropy", optimizer=opt,
                   metrics=["accuracy"])
    return model


def main():
    args = parse_args()

    data, labels = load_dataset(args.dataset)

    # One-hot encode labels: with_mask / without_mask
    lb = LabelBinarizer()
    labels = lb.fit_transform(labels)
    labels = to_categorical(labels)

    (train_x, test_x, train_y, test_y) = train_test_split(
        data, labels, test_size=0.20, stratify=labels, random_state=42
    )

    # Data augmentation for the training set
    aug = ImageDataGenerator(
        rotation_range=20,
        zoom_range=0.15,
        width_shift_range=0.2,
        height_shift_range=0.2,
        shear_range=0.15,
        horizontal_flip=True,
        fill_mode="nearest",
    )

    model = build_model(args.lr, args.epochs)
    print(model.summary())

    print("[INFO] training head...")
    history = model.fit(
        aug.flow(train_x, train_y, batch_size=args.batch_size),
        steps_per_epoch=len(train_x) // args.batch_size,
        validation_data=(test_x, test_y),
        validation_steps=len(test_x) // args.batch_size,
        epochs=args.epochs,
    )

    print("[INFO] evaluating network...")
    pred_idxs = model.predict(test_x, batch_size=args.batch_size)
    pred_idxs = np.argmax(pred_idxs, axis=1)
    print(classification_report(test_y.argmax(axis=1), pred_idxs,
                                 target_names=lb.classes_))

    print(f"[INFO] saving mask detector model to '{args.model}'...")
    model.save(args.model)

    # Plot training history
    n = args.epochs
    plt.style.use("ggplot")
    plt.figure()
    plt.plot(np.arange(0, n), history.history["loss"], label="train_loss")
    plt.plot(np.arange(0, n), history.history["val_loss"], label="val_loss")
    plt.plot(np.arange(0, n), history.history["accuracy"], label="train_acc")
    plt.plot(np.arange(0, n), history.history["val_accuracy"], label="val_acc")
    plt.title("Training Loss and Accuracy")
    plt.xlabel("Epoch #")
    plt.ylabel("Loss/Accuracy")
    plt.legend(loc="lower left")
    plt.savefig(args.plot)
    print(f"[INFO] training plot saved to '{args.plot}'")


if __name__ == "__main__":
    main()
