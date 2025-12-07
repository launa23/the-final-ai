from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List, Optional
from ultralytics import YOLO
import requests
from PIL import Image
from io import BytesIO

app = FastAPI()

# Tải model (Lần đầu chạy sẽ tự tải file yolov8n.pt khoảng 6MB)
model = YOLO('yolov8n.pt')

# --- DTOs ---
class ImageItem(BaseModel):
    imageId: int
    url: str

class BatchAutoLabelRequest(BaseModel):
    images: List[ImageItem]
    confidenceThreshold: float = 0.5
    targetClasses: Optional[List[str]] = None 

# --- API ENDPOINT ---
@app.post("/predict-batch")
async def predict_batch(req: BatchAutoLabelRequest):
    results_data = []

    print(f"Receiving batch request for {len(req.images)} images...")

    for img_item in req.images:
        try:
            # 1. Tải ảnh từ URL (Timeout 10s để tránh treo)
            response = requests.get(img_item.url, timeout=10)
            if response.status_code != 200:
                print(f"Failed to load image {img_item.imageId}")
                continue
            
            pil_image = Image.open(BytesIO(response.content))

            # 2. Chạy YOLO
            yolo_results = model(pil_image, conf=req.confidenceThreshold)

            predictions = []
            for result in yolo_results:
                for box in result.boxes:
                    # Lấy thông tin lớp (class)
                    class_id = int(box.cls[0])
                    class_name = model.names[class_id]
                    conf = float(box.conf[0])

                    # Lọc theo class (nếu có yêu cầu)
                    if req.targetClasses and class_name not in req.targetClasses:
                        continue

                    # Lấy tọa độ
                    coords = box.xyxy[0].tolist()
                    
                    predictions.append({
                        "label": class_name,
                        "confidence": conf,
                        "dataJson": {
                            "x1": int(coords[0]), "y1": int(coords[1]),
                            "x2": int(coords[2]), "y2": int(coords[3])
                        }
                    })
            
            # Chỉ trả về nếu có phát hiện
            if predictions:
                results_data.append({
                    "imageId": img_item.imageId,
                    "predictions": predictions
                })

        except Exception as e:
            print(f"Error processing image {img_item.imageId}: {e}")
            continue

    return {"results": results_data}

# Chạy server: uvicorn main:app --reload --port 8000