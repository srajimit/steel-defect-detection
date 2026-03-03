import torch
import torch.nn as nn
import torch.optim as optim
import mlflow
import mlflow.pytorch
import os
import pandas as pd
import warnings

warnings.filterwarnings("ignore", category=UserWarning)

# --- IMPORT YOUR MODULES ---
try:
    from data_loader import get_loaders
    from model import get_model
except ImportError:
    from src.data_loader import get_loaders
    from src.model import get_model

config = {
    "model_name": "dinov2_vits14",
    "batch_size": 32,
    "lr": 1e-4,
    "epochs": 10,
    "patience": 3,
    "data_dir": "data",
    "device": "cpu"
}

def log_prediction_table(model, val_loader, device, classes):
    """Generates a CSV of predictions vs actuals with probabilities"""
    model.eval()
    results = []
    print("--- Generating Prediction Table for Artifacts ---")
    with torch.no_grad():
        for images, labels in val_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            probs = torch.nn.functional.softmax(outputs, dim=1)
            conf, predicted = torch.max(probs, 1)
            
            for i in range(len(labels)):
                res_row = {
                    "actual": classes[labels[i].item()],
                    "predicted": classes[predicted[i].item()],
                    "confidence": conf[i].item()
                }
                for idx, cls_name in enumerate(classes):
                    res_row[f"prob_{cls_name}"] = probs[i][idx].item()
                results.append(res_row)

    df = pd.DataFrame(results)
    df.to_csv("models/validation_results.csv", index=False)
    mlflow.log_artifact("models/validation_results.csv")

def train_model():
    # 1. Start tracking early
    mlflow.set_tracking_uri("file:./mlruns")
    mlflow.set_experiment("Steel_Defect_Detection")
    
    # 2. ENABLE SYSTEM METRICS HERE (At the start!)
    mlflow.enable_system_metrics_logging()
    
    print("--- Initializing Data Loaders ---")
    train_loader, val_loader, num_classes = get_loaders(config['data_dir'], config['batch_size'])
    classes = train_loader.dataset.classes

    # Auto-detect GPU
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"--- Using Device: {device} ---")

    print(f"--- Loading Model: {config['model_name']} ---")
    model = get_model(config['model_name'], num_classes)
    model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.head.parameters(), lr=config['lr'])

    best_val_acc = 0.0
    early_stop_counter = 0
    os.makedirs("models", exist_ok=True)

    with mlflow.start_run() as run:
        mlflow.log_params(config)
        print("--- Training Started ---")

        for epoch in range(config['epochs']):
            # --- Training Phase ---
            model.train()
            running_loss, correct, total = 0.0, 0, 0
            for images, labels in train_loader:
                images, labels = images.to(device), labels.to(device)
                optimizer.zero_grad()
                outputs = model(images)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()
                
                running_loss += loss.item()
                _, predicted = outputs.max(1)
                total += labels.size(0)
                correct += predicted.eq(labels).sum().item()

            avg_train_loss = running_loss / len(train_loader)
            train_acc = 100 * correct / total

            # --- Validation Phase ---
            model.eval()
            val_running_loss, val_correct, val_total = 0.0, 0, 0
            with torch.no_grad():
                for images, labels in val_loader:
                    images, labels = images.to(device), labels.to(device)
                    outputs = model(images)
                    v_loss = criterion(outputs, labels)
                    val_running_loss += v_loss.item()
                    _, predicted = outputs.max(1)
                    val_total += labels.size(0)
                    val_correct += predicted.eq(labels).sum().item()

            avg_val_loss = val_running_loss / len(val_loader)
            val_acc = 100 * val_correct / val_total

            # Professional Logging
            print(f"Epoch {epoch+1} | T-Loss: {avg_train_loss:.4f} | T-Acc: {train_acc:.2f}% | V-Loss: {avg_val_loss:.4f} | V-Acc: {val_acc:.2f}%")
            mlflow.log_metric("train_loss", avg_train_loss, step=epoch)
            mlflow.log_metric("val_loss", avg_val_loss, step=epoch)
            mlflow.log_metric("train_acc", train_acc, step=epoch)
            mlflow.log_metric("val_acc", val_acc, step=epoch)

            # --- Early Stopping & Checkpointing ---
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                early_stop_counter = 0
                # Save the weights locally
                torch.save(model.state_dict(), "models/best_defect_model.pth")
                print(f"--> [SAVE] New Peak Accuracy: {val_acc:.2f}%")
            else:
                early_stop_counter += 1
                if early_stop_counter >= config['patience']:
                    print(f"Early stopping at epoch {epoch}")
                    break

        # --- AFTER TRAINING: LOG ARTIFACTS ---
        # Load the best weights back before logging the final model to MLflow
        model.load_state_dict(torch.load("models/best_defect_model.pth"))
        
        log_prediction_table(model, val_loader, device, classes)
        
        if os.path.exists("models/best_defect_model.pth"):
            mlflow.log_artifact("models/best_defect_model.pth")
            
        with open("models/classes.txt", "w") as f:
            for cls in classes: f.write(f"{cls}\n")
        mlflow.log_artifact("models/classes.txt")

        # Log the BEST model
        mlflow.pytorch.log_model(model, "defect_detection_model")
        
        print(f"\nTraining Complete. Best Accuracy: {best_val_acc:.2f}%")
        
        

if __name__ == "__main__":
    train_model()