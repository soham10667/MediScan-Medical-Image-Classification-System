import os
import json
import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix, roc_curve, auc

CLASSES = ["Normal", "Pneumonia"]

def evaluate_model(model, test_loader, device, output_dir="outputs", results_dir="results"):
    os.makedirs(os.path.join(output_dir, "confusion_matrix"), exist_ok=True)
    os.makedirs(os.path.join(output_dir, "roc_curves"), exist_ok=True)
    os.makedirs(results_dir, exist_ok=True)
    
    model.eval()
    all_preds = []
    all_labels = []
    all_probs = []
    all_paths = []
    
    misclassifications = []
    test_eval_records = []
    
    with torch.no_grad():
        for images, labels, paths in test_loader:
            images = images.to(device)
            outputs = model(images)
            probs = torch.softmax(outputs, dim=1)
            preds = torch.argmax(probs, dim=1)
            
            preds_np = preds.cpu().numpy()
            labels_np = labels.numpy()
            probs_np = probs.cpu().numpy()
            
            for idx in range(len(labels_np)):
                actual_cls = CLASSES[labels_np[idx]].upper()
                pred_cls = CLASSES[preds_np[idx]].upper()
                conf = float(probs_np[idx][preds_np[idx]]) * 100
                is_correct = (labels_np[idx] == preds_np[idx])
                img_path = paths[idx]
                
                record = {
                    "image_path": img_path,
                    "filename": os.path.basename(img_path),
                    "actual_class": actual_cls,
                    "predicted_class": pred_cls,
                    "confidence": round(conf, 2),
                    "correct": is_correct
                }
                test_eval_records.append(record)
                
                if not is_correct:
                    misclassifications.append(record)
                    
            all_preds.extend(preds_np)
            all_labels.extend(labels_np)
            all_probs.extend(probs_np)
            
    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    all_probs = np.array(all_probs)
    
    report = classification_report(all_labels, all_preds, target_names=CLASSES, output_dict=True)
    cm = confusion_matrix(all_labels, all_preds)
    
    # Save misclassified_samples.json
    with open(os.path.join(results_dir, "misclassified_samples.json"), "w") as f:
        json.dump(misclassifications, f, indent=4)
        
    # Save test_eval_records.json
    with open(os.path.join(results_dir, "test_eval_records.json"), "w") as f:
        json.dump(test_eval_records, f, indent=4)
        
    # Plot Confusion Matrix
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=CLASSES, yticklabels=CLASSES)
    plt.title("Confusion Matrix")
    plt.ylabel("True Label")
    plt.xlabel("Predicted Label")
    plt.tight_layout()
    cm_path = os.path.join(output_dir, "confusion_matrix", "confusion_matrix.png")
    plt.savefig(cm_path)
    plt.close()
    
    # Plot ROC Curve
    fpr, tpr, _ = roc_curve(all_labels, all_probs[:, 1])
    roc_auc = auc(fpr, tpr)
    
    plt.figure(figsize=(6, 5))
    plt.plot(fpr, tpr, color="darkorange", lw=2, label=f"ROC curve (AUC = {roc_auc:.3f})")
    plt.plot([0, 1], [0, 1], color="navy", lw=2, linestyle="--")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("Receiver Operating Characteristic (ROC)")
    plt.legend(loc="lower right")
    plt.tight_layout()
    roc_path = os.path.join(output_dir, "roc_curves", "roc_curve.png")
    plt.savefig(roc_path)
    plt.close()
    
    metrics = {
        "accuracy": report["accuracy"],
        "precision": report["weighted avg"]["precision"],
        "recall": report["weighted avg"]["recall"],
        "f1_score": report["weighted avg"]["f1-score"],
        "roc_auc": roc_auc,
        "per_class": {cls: report[cls] for cls in CLASSES},
        "total_test_samples": len(test_eval_records),
        "correct_samples": len(test_eval_records) - len(misclassifications),
        "misclassified_samples": len(misclassifications)
    }
    
    with open(os.path.join(output_dir, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=4)
        
    return metrics
