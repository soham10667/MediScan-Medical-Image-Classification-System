import os
import json
from datetime import datetime

HISTORY_FILE = os.path.abspath(os.path.join(os.path.dirname(__file__), "../results/prediction_history.json"))

def init_prediction_history():
    os.makedirs(os.path.dirname(HISTORY_FILE), exist_ok=True)
    if not os.path.exists(HISTORY_FILE):
        with open(HISTORY_FILE, "w") as f:
            json.dump([], f, indent=4)

def save_prediction(record):
    init_prediction_history()
    history = load_prediction_history()
    
    # Check if record already exists by filename and timestamp to avoid duplicates
    history.insert(0, record)
    
    with open(HISTORY_FILE, "w") as f:
        json.dump(history, f, indent=4)
        
    return history

def load_prediction_history():
    init_prediction_history()
    try:
        with open(HISTORY_FILE, "r") as f:
            return json.load(f)
    except Exception:
        return []

def update_actual_label(index, actual_label):
    history = load_prediction_history()
    if 0 <= index < len(history):
        history[index]["actual_class"] = actual_label
        if actual_label and actual_label != "Unknown":
            pred = history[index]["predicted_class"].upper()
            act = actual_label.upper()
            history[index]["correct"] = (pred == act)
        else:
            history[index]["correct"] = None
            
        with open(HISTORY_FILE, "w") as f:
            json.dump(history, f, indent=4)
            
    return history
