# 🔌 Wire Defect Detection with ResNet50

> An end-to-end deep learning system for detecting industrial wire defects using ResNet50, ONNX, and Gradio — from training to deployment.

---

## 📌 Overview

This project implements a deep learning model for classifying surface defects in industrial wires using ResNet50 with Transfer Learning. The final model is converted to ONNX format and served through a simple Gradio web interface.

### 🎯 Defect Classes:

| Class | Description |
|-------|-------------|
| ✅ Good | No defect, wire is healthy |
| ⚠️ Pulled Strands | Wire strands are pulled or stretched |
| ❌ Cut Strands | Wire strands are cut or broken |

---

## 🧠 Challenges & Solutions

| Challenge | Solution |
|-----------|----------|
| Limited data (only 280 training images) | Transfer Learning with ResNet50 + Strong Data Augmentation |
| Severe Overfitting | Dropout, Weight Decay, Early Stopping, and Learning Rate Reduction |
| Low initial accuracy (~70%) | Hyperparameter tuning, increased epochs, and regularization |
| Web Deployment | ONNX conversion for fast inference + Gradio UI |
| Large model upload to GitHub | Released via GitHub Releases (instead of LFS) |

---

## 📊 Final Results

| Metric | Value |
|--------|-------|
| Test Accuracy | 83.00% |
| Training Samples | 280 images |
| Test Samples | ~70 images |
| Inference Time | ~4.1 ms |
| ONNX Model Size | ~90 MB |

> ✅ Despite limited data, the model achieved 83% accuracy with industrial-ready inference speed.

---

## 🛠️ Tech Stack

- PyTorch + Torchvision (training & model building)
- ONNX + ONNX Runtime (optimization & fast inference)
- Gradio (web UI)
- OpenCV / Pillow (image processing)
- GitHub Releases (model distribution)

---

## 🚀 How to Run (Locally)

### 1. Clone the repository

git clone https://github.com/hatamzadeh86/wire_defect_detection.git
cd wire_defect_detection
### 2. Install dependencies

pip install -r requirements.txt
### 3. Download the ONNX model (from Releases)

🔗 [Download ONNX Model (resnet50_wire_defect.onnx)](https://github.com/hatamzadeh86/wire_defect_detection/releases/download/model_onnx/resnet50_wire_defect.onnx)

Place the file next to demo_standalone.py.

### 4. Run the demo

python demo_standalone.py
Then open your browser at:

http://127.0.0.1:7860
---

## 📁 Project Structure

wire_defect_detection/
│
├── Dataset/                      # ImageFolder structure
│   ├── train/
│   │   ├── good/
│   │   ├── pulled_strands/
│   │   └── cut_strands/
│   └── test/
│       ├── good/
│       ├── pulled_strands/
│       └── cut_strands/
│
├── models/                       # (optional) model storage
├── config.py                     # Configuration
├── model.py                      # Model architecture
├── train.py                      # Training script
├── dataset.py                    # Data loader
├── optimize.py                   # ONNX conversion
├── demo_standalone.py            # Gradio demo (standalone)
├── requirements.txt              # Dependencies
└── README.md                     # This file
---

## 📹 Video Demo

🎥 Watch the model in action:

[🔗 Demo Video Link](https://www.linkedin.com/feed/update/your-link-here)

---

## 📄 License

This project is licensed under the MIT License.

---

## 🤝 Connect with Me

- LinkedIn: [Amir Mohammad Hatamzadeh](https://www.linkedin.com/in/amir-mohammad-hatemzadeh-44b2a138b)
- GitHub: [hatamzadeh86](https://github.com/hatamzadeh86)
- Email: in Linkedin

---

> ⭐ If you found this project useful, please give it a Star and share it with others.
