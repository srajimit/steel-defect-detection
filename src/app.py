import torch
import io
import os
import logging
import uvicorn
from datetime import datetime
from fastapi import FastAPI, UploadFile, File, HTTPException
from PIL import Image
import torchvision.transforms as T
from src.model import get_model 

# 1. Setup Logging Configuration
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
LOG_FILE_PATH = os.path.join(BASE_DIR, "steel_api_usage.log")

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(LOG_FILE_PATH, mode='a'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

app = FastAPI(title="Steel Defect Detection API")

# 2. Load Model
CLASS_NAMES = ["Crazing", "Inclusion", "Patches", "Pitted", "Rolled", "Scratches"]
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

try:
    model = get_model("dinov2_vits14", num_classes=6)
    model.load_state_dict(torch.load("models/best_defect_model.pth", map_location=device))
    model.to(device).eval()
    logger.info("Steel Defect Model loaded successfully.")
except Exception as e:
    logger.error(f"Failed to load model: {str(e)}")

# Define Image Transform
transform = T.Compose([
    T.Resize((224, 224)),
    T.ToTensor(),
    T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

@app.get("/")
def home():
    return {"status": "Active", "system": "Steel Defect Detection", "logging": "Enabled"}

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    start_time = datetime.now()
    try:
        # 3. Image Processing
        img_bytes = await file.read()
        img = Image.open(io.BytesIO(img_bytes)).convert('RGB')
        img_tensor = transform(img).unsqueeze(0).to(device)
        
        # 4. Model Inference
        with torch.no_grad():
            outputs = model(img_tensor)
            probs = torch.nn.functional.softmax(outputs, dim=1)
            conf, pred_idx = torch.max(probs, 1)

        pred = CLASS_NAMES[pred_idx.item()] # 
        
        # 5. logging
        duration = datetime.now() - start_time
        logger.info(f"PREDICTION: File={file.filename} | Result={pred} | Conf={conf.item():.4f} | Time={duration}")

        return {
            "prediction": pred,
            "confidence": round(float(conf.item()), 4),
            "filename": file.filename,
            "status": "Success"
        }

    except Exception as e:
        logger.error(f"PREDICTION ERROR for {file.filename}: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    
    uvicorn.run(app, host="0.0.0.0", port=8000)