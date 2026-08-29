import os
import torch

BASE_DIR = os.path.abspath(os.path.dirname(__file__))

# Dataset Root Auto-Detection
DATASET_SEARCH_PATHS = [
    os.path.join(BASE_DIR, "data", "chest_xray"),
    os.path.join(BASE_DIR, "data", "ChestXRay"),
    os.path.join(BASE_DIR, "data")
]

DATASET_ROOT = DATASET_SEARCH_PATHS[-1]
for path in DATASET_SEARCH_PATHS:
    if os.path.exists(os.path.join(path, "train")):
        DATASET_ROOT = path
        break

IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32
NUM_CLASSES = 2
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

MODELS_DIR = os.path.join(BASE_DIR, "models")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
OUTPUTS_DIR = os.path.join(BASE_DIR, "outputs")
EXPERIMENTS_DIR = os.path.join(BASE_DIR, "experiments")

MODEL_PATHS = {
    "resnet50": os.path.join(MODELS_DIR, "resnet50_best.pt"),
    "efficientnet_b0": os.path.join(MODELS_DIR, "efficientnet_b0_best.pt")
}

CLASS_MAPPING_FILE = os.path.join(RESULTS_DIR, "class_mapping.json")
DATASET_INFO_FILE = os.path.join(RESULTS_DIR, "dataset_info.json")
