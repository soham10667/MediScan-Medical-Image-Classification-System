import os
import sys
import json
import logging

# Add project root directory to sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from config import BASE_DIR, RESULTS_DIR

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

class JSONDataLoader:
    """Centralized JSON Data Service for MediScan AI"""
    def __init__(self, results_dir=None):
        self.results_dir = results_dir if results_dir else RESULTS_DIR

    def load_json(self, file_path_or_name, default=None):
        if not file_path_or_name:
            return default if default is not None else {}
            
        full_path = file_path_or_name if os.path.isabs(file_path_or_name) else os.path.join(self.results_dir, file_path_or_name)
        if not os.path.exists(full_path):
            logging.warning(f"JSON file not found: {full_path}")
            return default if default is not None else {}
            
        try:
            with open(full_path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception as e:
            logging.error(f"Error parsing JSON file {full_path}: {str(e)}")
            return default if default is not None else {}

    def get_dataset_info(self):
        return self.load_json("dataset_info.json", default={})

    def get_class_mapping(self):
        return self.load_json("class_mapping.json", default={})

    def get_model_metrics(self, arch="resnet50"):
        filename = f"{arch.lower()}_metrics.json"
        return self.load_json(filename, default={})

    def get_training_history(self, arch="resnet50"):
        filename = f"{arch.lower()}_training_history.json"
        return self.load_json(filename, default={})

    def get_prediction_history(self):
        return self.load_json("prediction_history.json", default=[])

    def get_dataset_index(self):
        return self.load_json("dataset_image_index.json", default={})

    def scan_all_json_files(self):
        found_files = {}
        if os.path.exists(self.results_dir):
            for file in os.listdir(self.results_dir):
                if file.endswith(".json"):
                    full_p = os.path.join(self.results_dir, file)
                    found_files[file] = self.load_json(full_p)
        return found_files

# Global singleton loader instance
json_service = JSONDataLoader()
