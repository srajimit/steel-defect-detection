import pandas as pd
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

def get_validation_metrics(csv_path):
    # 1. Load your specific CSV
    df = pd.read_csv(csv_path)
    
    # Class names for the NEU Steel Dataset
    class_names = ["crazing", "inclusion", "patches", "pitted_surface", "rolled-in_scale", "scratches"]
    
    # Map your CSV column names
    y_true = df['actual']
    y_pred = df['predicted']
    
    # 2. Global Performance
    acc = accuracy_score(y_true, y_pred)
    report = classification_report(y_true, y_pred, target_names=class_names)
    
    print(f"--- Global Validation Accuracy: {acc*100:.2f}% ---")
    print("\n--- Detailed Classification Report (Precision, Recall, F1) ---")
    print(report)

    # 3. Industry Breakdown: TP, FP, FN, TN per class
    cm = confusion_matrix(y_true, y_pred, labels=class_names)
    
    print("\n--- Per-Class Confusion Metrics ---")
    print(f"{'Defect Class':<18} | {'TP':<5} | {'FP':<5} | {'FN':<5} | {'TN':<5}")
    print("-" * 52)

    for i, name in enumerate(class_names):
        tp = cm[i, i]
        fp = cm[:, i].sum() - tp
        fn = cm[i, :].sum() - tp
        tn = cm.sum() - (tp + fp + fn)
        
        print(f"{name:<18} | {tp:<5} | {fp:<5} | {fn:<5} | {tn:<5}")

if __name__ == "__main__":
    get_validation_metrics(r"C:\Users\91994\defect_detection\models\validation_results.csv")