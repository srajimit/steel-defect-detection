**_Steel Surface Defect Detection_**
This repository contains a full-lifecycle Machine Learning project for industrial quality control. It leverages Self-Supervised Learning (DINOv2) to identify and classify surface defects in steel production with 98.06% accuracy.

**_1. Data & Integrity_**
Dataset: NEU Surface Defect Database (6 classes: Crazing, Inclusion, Patches, Pitted, Rolled-in Scale, Scratches).

**_Data Integrity:_** To ensure model robustness, the dataset was audited for class balance (60 images per class in validation).

**_Preprocessing:_**
Resizing: Standardized to 224×224 for Vision Transformer compatibility.

Normalization: Applied ImageNet-standard mean [0.485,0.456,0.406] and std [0.229,0.224,0.225] to align with pre-trained DINOv2 weights.

**_2. Model Architecture: Why DINOv2?_**
In industrial settings, lighting and texture vary significantly. I chose DINOv2 (Vision Transformer - ViT-S/14) because:
Feature Richness: Unlike standard CNNs, DINOv2’s self-supervised pre-training on 142M images allows it to understand complex textures and "context" without needing millions of labeled steel images.

Efficiency: The "Small" variant provides a perfect balance between high accuracy and low latency, crucial for real-time production lines.

**_3. Training & MLflow Tracking_**
Optimization: Fine-tuned using Cross-Entropy Loss and AdamW optimizer.
Experiment Management: MLflow was utilized to track every training run.
Artifacts: Model weights (.pth) were versioned and stored.
Metrics Tracking: Real-time logging of Loss and Accuracy curves to identify the "Best" epoch and avoid overfitting.

**_4. Evaluation & Performance_**
The model was validated on an unseen test set to ensure "Generalization."

### Key Metrics

| Metric                 | Result       | Industry Significance                           |
| :--------------------- | :----------- | :---------------------------------------------- |
| **Accuracy**           | 98.06%       | High reliability for automated inspection.      |
| **Recall (Scratches)** | 100%         | Zero missed critical defects (Safety Priority). |
| **Average Latency**    | ~137ms       | Supports real-time "On-the-Edge" processing.    |
| **Throughput**         | 7.28 img/sec | Processes ~430 images per minute.               |

### Confidence Scores

The model demonstrates high certainty, with average Confidence Scores > 0.95. In production, I implement a "Confidence Threshold" (Ex: 0.80); any prediction below this is flagged for manual human review, ensuring an extra layer of safety.

**_5. Deployment & Docker_**
To move the model from a "Research Notebook" to "Production," I containerized the entire environment.

FastAPI: Provides a high-performance REST API for real-time single-image inference.

Batch Worker: A dedicated script for processing large historical datasets via Docker Volume Mounting.

Portability: Docker ensures the model runs identically on a developer's Windows laptop (WSL2) or a Linux-based factory server.

# Run the Production API

docker run -p 8000:8000 --name steel-api -v ${PWD}/src:/app/src steel-app:v1

**_6. Challenges & Solutions_**
Challenge: High memory usage of Vision Transformers in containers.

Solution: Optimized the Dockerfile using a slim Python base image and removed build-time cache to keep the image lightweight.

Challenge: "Inclusion" vs. "Pitted Surface" similarity.

Solution: Performed Confusion Matrix analysis which revealed a slight drop in Recall for Inclusions. Recommended data augmentation (rotation/brightness) for these specific classes.

**Challenge:** Standard PyTorch inference on CPU can be resource-intensive for high-speed lines.
**Future Solution:** I am evaluating a transition to **ONNX Runtime** or **OpenVINO**. This would allow the model to run on edge devices with 2x-4x faster inference without requiring expensive NVIDIA GPUs.

**_ 7. Project Structure _**

Inside src:
data_loader.py - Loads the data and preprocess
model.py - DinoV2 Architecture
train.py - Training the model
inference.py - Batchprocessing engine
app.py - FastAPI production script
Best Model will be placed in:\models as best_defect_model.pth

**_8. Installation and Execution _**

1. Build the Production Image
   Building the Docker image packages your Python version, PyTorch, DINOv2, and FastAPI into a single, portable unit.

# Build the image and tag it as 'v1'

docker build -t steel-app:v1 .

2. Mode A: Real-Time API (FastAPI)
   Use this mode to integrate the model with a web dashboard or a factory camera feed.

# Run the API with Volume Mapping for live code updates

docker run --rm -p 8000:8000 --name steel-api `  -v ${PWD}/src:/app/src`
-v ${PWD}/models:/app/models `
steel-app:v1

How to test the API:
Open the browser to http://127.0.0.1:8000/docs.
Click the POST /predict endpoint.
![alt text](image.png)
Click "Try it out", upload a steel image, and hit Execute.
![alt text](image-1.png)
A JSON response with the class, confidence, and latency will be recived
![alt text](image-2.png)

3. Mode B: High-Throughput Batch Inference
   Use this mode to process batches of images at once and save the results to a CSV.

# Map local 'test_images' folder to the container's '/app/data'

docker run --rm `  -v ${PWD}/tests/test_folder:/app/data`
-v ${PWD}/src:/app/src `  -v ${PWD}/models:/app/models`
steel-app:v1 python -m src.inference

## 9. Future Roadmap (Production Phase 2)

While Phase 1 focused on model accuracy and containerization, the following are planned for the scaling phase:

1. **Orchestration:** Deploying the Docker image to a **Kubernetes** cluster to handle high-traffic loads and automatic self-healing.
2. **Uptime Monitoring:** Integrating **Prometheus and Grafana** to track API uptime, error rates, and real-time inference latency.
3. **Model Quantization:** Converting the DINOv2 weights to **TensorRT** to further reduce latency for ultra-high-speed production lines.

---

**Developed by [Rajalakshmi S]** _Machine Learning Engineer_ [www.linkedin.com/in/dr-rajalakshmi-shenbaga-moorthy-ab8a3a169]
