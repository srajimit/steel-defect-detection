import torch
import torchvision.transforms as T
from PIL import Image
import os
import time
import pandas as pd
from model import get_model

def run_performance_test(folder_path, model_path="models/best_defect_model.pth"):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"--- Running Inference on {device} ---")
    
    # 1. Load Model
    model = get_model("dinov2_vits14", num_classes=6)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device).eval()
    
    # 2. Preprocessing
    transform = T.Compose([
        T.Resize((224, 224)),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    results = []
    latencies = []
    image_files = [f for f in os.listdir(folder_path) if f.endswith(('.jpg', '.png', '.jpeg'))]
    
    # 3. First run is always slower due to cache loading
    dummy_input = torch.randn(1, 3, 224, 224).to(device)
    with torch.no_grad():
        _ = model(dummy_input)

    # 4. Inference Loop
    with torch.no_grad():
        for img_name in image_files:
            img_path = os.path.join(folder_path, img_name)
            img = Image.open(img_path).convert('RGB')
            img_tensor = transform(img).unsqueeze(0).to(device)
            
            # Start Timer
            start_time = time.perf_counter()
            
            output = model(img_tensor)
            
            # End Timer
            end_time = time.perf_counter()
            latency = (end_time - start_time) * 1000 # Convert to milliseconds
            latencies.append(latency)
            
            probs = torch.nn.functional.softmax(output, dim=1)
            conf, pred = torch.max(probs, 1)
            
            results.append({
                "image": img_name,
                "class": pred.item(),
                "conf": round(conf.item(), 4),
                "latency_ms": round(latency, 2)
            })

    # 5. Metrics Calculation
    avg_latency = sum(latencies) / len(latencies)
    throughput = 1000 / avg_latency # Images per second
    
    print(f"\n--- Performance Results ---")
    print(f"Average Latency: {avg_latency:.2f} ms")
    print(f"Throughput: {throughput:.2f} images/sec")
    
    # Save to CSV
    df = pd.DataFrame(results)
    df.to_csv("test_results.csv", index=False)
    return avg_latency, throughput

if __name__ == "__main__":
    # 1. Check if we are running inside Docker
    # Docker containers usually have a '.dockerenv' file at the root
    if os.path.exists("/.dockerenv"):
        image_folder = "/app/data"
        print("--- Running inside DOCKER environment ---")
    else:
        # 2. Fallback to your local Windows path
        image_folder = "tests/test_folder"
        print("--- Running on LOCAL Windows environment ---")

    run_performance_test(image_folder)