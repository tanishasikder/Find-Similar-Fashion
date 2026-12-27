from pathlib import Path
from pydantic_settings import BaseSettings

class Settings(BaseSettings):
    # Project root: this file is in src/core, two folders down
    direct: Path = Path(__file__).resolve().parents[2]

paths = {
    "image_fashion_dir": "data/Fashion_Images/image_data",
    "annotation_dir": "data/Fashion Data/annotations",
    "image_model": "src/models",
    "train_labels": "data/Fashion Data/annotations/train_annotations.json",
    "type_label": "data/Fashion Data/labels",
    "fashion_labels": "data/Fashion Data/annotations_processed/clothing_labels.json",
    "cropped_images": "data/Fashion_Images/final_img",
    "cropped_csv": "data/Labels/image_crop.csv",
    "class_labels": "data/Labels/image_extraction_classes.json"
}

def fashion_data(direct : Path):
    return direct / paths['image_fashion_dir']

def annotation_dir(direct : Path):
    return direct / paths['annotation_dir']

def image_model(direct : Path):
    return direct / paths['image_model']

def train_labels(direct : Path):
    return direct / paths['train_labels']

def type_label(direct : Path):
    return direct / paths['type_label']

def fashion_labels(direct : Path):
    return direct / paths['fashion_labels']

def cropped_images(direct : Path):
    return direct / paths['cropped_images']

def cropped_csv(direct : Path):
    return direct / paths['cropped_csv']

def class_labels(direct : Path):
    return direct / paths['class_labels']


