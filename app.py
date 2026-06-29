from fastapi import FastAPI, File, UploadFile
from PIL import Image
import numpy as np
import onnxruntime as ort
import io

app = FastAPI()

# بارگذاری مدل ONNX
session = ort.InferenceSession("model.onnx")
input_name = session.get_inputs()[0].name

def preprocess_image(image_bytes):
    image = Image.open(io.BytesIO(image_bytes)).convert('RGB')
    image = image.resize((224, 224))
    image = np.array(image).astype(np.float32) / 255.0
    # نرمال‌سازی با میانگین و انحراف معیار ImageNet
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])
    image = (image - mean) / std
    image = np.transpose(image, (2, 0, 1))  # HWC -> CHW
    image = np.expand_dims(image, axis=0)  # اضافه کردن batch dimension
    return image

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    image_bytes = await file.read()
    input_tensor = preprocess_image(image_bytes)
    
    # اجرای مدل
    outputs = session.run(None, {input_name: input_tensor})
    predictions = outputs[0]
    
    # کلاس پیش‌بینی شده
    class_id = np.argmax(predictions, axis=1)[0]
    confidence = np.max(predictions) * 100
    
    # اسم کلاس‌ها رو باید خودت بر اساس دیتاستت مشخص کنی
    class_names = ['class1', 'class2', 'class3', 'class4']  # اینو عوض کن
    
    return {
        "predicted_class": class_names[class_id],
        "confidence": f"{confidence:.2f}%",
        "class_id": int(class_id)
    }

# برای اجرا: uvicorn app:app --host 0.0.0.0 --port 8000