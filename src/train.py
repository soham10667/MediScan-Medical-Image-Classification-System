import os
import json
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import ReduceLROnPlateau
import mlflow
import mlflow.pytorch
import matplotlib.pyplot as plt
from src.dataset import get_dataloaders
from src.augmentation import get_train_augmentation, get_eval_transforms
from src.model import get_model
from src.evaluate import evaluate_model

CLASSES = ["Normal", "Pneumonia"]

def train_model(
    data_dir="data",
    architecture="resnet50",
    epochs=10,
    batch_size=16,
    lr=1e-4,
    dropout=0.4,
    experiment_name="MediScan_Experiments",
    save_model_path="models/best_resnet50.pt",
    output_dir="outputs"
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    mlflow.set_experiment(experiment_name)
    
    train_dir = os.path.join(data_dir, "train")
    val_dir = os.path.join(data_dir, "val")
    test_dir = os.path.join(data_dir, "test")
    
    train_loader, val_loader, test_loader, _ = get_dataloaders(
        train_dir, val_dir, test_dir,
        train_transform=get_train_augmentation(),
        eval_transform=get_eval_transforms(),
        batch_size=batch_size
    )
    
    model = get_model(architecture=architecture, num_classes=len(CLASSES), dropout_rate=dropout)
    model.to(device)
    
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=2)
    
    best_val_loss = float("inf")
    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
    
    with mlflow.start_run(run_name=f"{architecture}_run"):
        mlflow.log_params({
            "architecture": architecture,
            "epochs": epochs,
            "batch_size": batch_size,
            "learning_rate": lr,
            "dropout": dropout,
            "optimizer": "Adam"
        })
        
        for epoch in range(epochs):
            model.train()
            train_loss, train_correct, train_total = 0.0, 0, 0
            
            for images, labels, _ in train_loader:
                images, labels = images.to(device), labels.to(device)
                optimizer.zero_grad()
                outputs = model(images)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()
                
                train_loss += loss.item() * images.size(0)
                _, preds = torch.max(outputs, 1)
                train_correct += torch.sum(preds == labels.data).item()
                train_total += images.size(0)
                
            epoch_train_loss = train_loss / (train_total if train_total > 0 else 1)
            epoch_train_acc = train_correct / (train_total if train_total > 0 else 1)
            
            # Validation
            model.eval()
            val_loss, val_correct, val_total = 0.0, 0, 0
            with torch.no_grad():
                for images, labels, _ in val_loader:
                    images, labels = images.to(device), labels.to(device)
                    outputs = model(images)
                    loss = criterion(outputs, labels)
                    
                    val_loss += loss.item() * images.size(0)
                    _, preds = torch.max(outputs, 1)
                    val_correct += torch.sum(preds == labels.data).item()
                    val_total += images.size(0)
                    
            epoch_val_loss = val_loss / (val_total if val_total > 0 else 1)
            epoch_val_acc = val_correct / (val_total if val_total > 0 else 1)
            
            scheduler.step(epoch_val_loss)
            
            history["train_loss"].append(epoch_train_loss)
            history["val_loss"].append(epoch_val_loss)
            history["train_acc"].append(epoch_train_acc)
            history["val_acc"].append(epoch_val_acc)
            
            mlflow.log_metrics({
                "train_loss": epoch_train_loss,
                "val_loss": epoch_val_loss,
                "train_accuracy": epoch_train_acc,
                "val_accuracy": epoch_val_acc
            }, step=epoch)
            
            print(f"Epoch {epoch+1}/{epochs} | Train Loss: {epoch_train_loss:.4f} Acc: {epoch_train_acc:.4f} | Val Loss: {epoch_val_loss:.4f} Acc: {epoch_val_acc:.4f}")
            
            if epoch_val_loss < best_val_loss:
                best_val_loss = epoch_val_loss
                os.makedirs(os.path.dirname(save_model_path), exist_ok=True)
                torch.save(model.state_dict(), save_model_path)
                
        # Save training curves
        os.makedirs(os.path.join(output_dir, "training_curves"), exist_ok=True)
        plt.figure(figsize=(10, 4))
        plt.subplot(1, 2, 1)
        plt.plot(history["train_loss"], label="Train Loss")
        plt.plot(history["val_loss"], label="Val Loss")
        plt.title("Loss Curves")
        plt.legend()
        
        plt.subplot(1, 2, 2)
        plt.plot(history["train_acc"], label="Train Acc")
        plt.plot(history["val_acc"], label="Val Acc")
        plt.title("Accuracy Curves")
        plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, "training_curves", f"{architecture}_curves.png"))
        plt.close()
        
        # Test evaluation
        if os.path.exists(save_model_path):
            model.load_state_dict(torch.load(save_model_path))
        test_metrics = evaluate_model(model, test_loader, device, output_dir=output_dir)
        mlflow.log_metrics({
            "test_accuracy": test_metrics["accuracy"],
            "test_precision": test_metrics["precision"],
            "test_recall": test_metrics["recall"],
            "test_f1_score": test_metrics["f1_score"]
        })
        
        mlflow.pytorch.log_model(model, "model")
        
    return history, test_metrics

if __name__ == "__main__":
    train_model()
