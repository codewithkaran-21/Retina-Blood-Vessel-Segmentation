import os 
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
import numpy as np 
import cv2
from glob import glob 
from sklearn.utils import shuffle
import tensorflow as tf 
from tensorflow.keras.callbacks import ModelCheckpoint, CSVLogger, ReduceLROnPlateau, BackupAndRestore
from tensorflow.keras.metrics import Precision, Recall
from model import build_unet



H = 512
W = 512

def create_dir(path):
    if not os.path.exists(path):
        os.makedirs(path)

def load_data(path):
    x = sorted(glob(os.path.join(path, "image", "*.jpg")))
    y = sorted(glob(os.path.join(path, "mask", "*.jpg")))

    return x, y

def shuffling(x, y, random_state = 42):
    x, y = shuffle(x, y, random_state=42)

    return x, y


if __name__ == "__main__":
    np.random.seed(42)
    tf.random.set_seed(42)

    """Directory to save files"""
    create_dir("files")

    batch_size = 2
    lr = le-4 
    epochs = 100
    model_path = os.path.join("files", "model.h5")
    csv_path = os.path.join("files", "data.csv")

    """ Dataset """
    dataset_path = "new_data"

    train_path = os.path.join(dataset_path, "train")
    valid_path = os.path.join(dataset_path, "test")

    train_x, train_y = load_data(train_path)
    train_x, train_y = shuffling(train_x, train_y)
    valid_x, valid_y = load_data(valid_path)

    print(f"Train: {len(train_x)} - {len(train_y)}")
    print(f"Valid: {len(valid_x)} - {len(valid_y)}")


