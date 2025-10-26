# 🚗 Driver Drowsiness Detection System (PyTorch + CUDA)

## 🔍 Overview
This project builds a **real-time Driver Drowsiness Detection System** using **deep learning** and **computer vision**.  
It monitors a driver’s **eye and mouth activity** through a webcam and alerts them if signs of **drowsiness** (closed eyes or yawning) are detected.

The system uses a **multi-head MobileNetV2** model trained in **PyTorch** with **GPU acceleration (CUDA)** to perform two tasks simultaneously:
- **Eye State Detection:** Open vs Closed  
- **Mouth State Detection:** Yawn vs No-Yawn  

It then fuses both predictions to decide if the driver is **Drowsy** or **Alert**, triggering an audible alarm when necessary.

---

## 🎯 Objectives
- Detect **drowsiness in real-time** using a webcam feed.  
- Achieve high recall (catch all drowsy cases) with low latency.  
- Run efficiently on consumer GPUs (e.g., RTX 4050).  
- Provide a fully modular, notebook-based project pipeline for easy understanding.

---

## ⚙️ System Architecture

```
                ┌──────────────────────────────┐
                │   Webcam / Video Feed        │
                └──────────────┬───────────────┘
                               │
                     (Mediapipe Face Detection)
                               │
                    ┌──────────▼──────────┐
                    │  Cropped Face Frame │
                    └──────────┬──────────┘
                               │
                      (224×224 Preprocessing)
                               │
                  ┌────────────▼────────────┐
                  │  MobileNetV2 Backbone   │
                  ├───────────┬─────────────┤
                  │  Eye Head │ Mouth Head  │
                  └─────┬─────┴──────┬──────┘
                        │            │
                    Eye Prob      Mouth Prob
                        └────┬──────┘
                             │
                 Drowsy = EyeClosed OR Yawn
                             │
                   Alert = Continuous Beep
```

---

## 🧠 Model Summary

| Component | Description |
|------------|--------------|
| **Backbone** | MobileNetV2 (pretrained on ImageNet) |
| **Heads** | Two fully connected layers: one for eyes, one for mouth |
| **Loss** | Binary Cross Entropy for each head (averaged) |
| **Optimizer** | AdamW (with weight decay 1e-4) |
| **Input Size** | 224 × 224 RGB |
| **FPS** | ~60 on RTX 4050 |
| **Alert logic** | Triggers alarm if drowsy detected for ≥10 consecutive frames |

---

## 🧩 Dataset Structure

Your dataset should be organized as:

```
data/
├── train/
│   ├── Closed_Eyes/
│   ├── Open_Eyes/
│   ├── Yawn/
│   └── No_yawn/
├── val/
│   ├── Closed_Eyes/
│   ├── Open_Eyes/
│   ├── Yawn/
│   └── No_yawn/
└── test/
    ├── Closed_Eyes/
    ├── Open_Eyes/
    ├── Yawn/
    └── No_yawn/
```

- **Closed_Eyes** → driver’s eyes closed  
- **Open_Eyes** → driver’s eyes open  
- **Yawn** → mouth open (yawning)  
- **No_yawn** → mouth closed  

> You can use datasets such as *YawDD*, *MRL Eye Dataset*, or manually collected labeled frames.

---

## 🧱 Project File Structure

```
Driver_Drowsiness_Detection/
│
├── data/                      # Dataset (train/val/test)
│
├── checkpoints/               # Saved model checkpoints
│   ├── best_multihead_stage1.pth
│   ├── best_multihead_stage2.pth
│   └── final_multihead.pth
│
├── outputs/                   # Training logs and metrics
│   ├── multihead_training_history.json
│   └── multihead_test_metrics.json
│
├── notebooks/
│   ├── 1_Data_Preparation.ipynb        # dataset setup & preprocessing
│   ├── 2_MultiHead_Training.ipynb      # model training + fine-tuning
│   ├── 3_MultiHead_Evaluation.ipynb    # model evaluation & confusion matrix
│   ├── 4_Inference.ipynb               # single image testing
│   ├── 5_MultiHead_RealTime.ipynb      # real-time webcam detection
│   └── 6_Optimization.ipynb (optional) # ONNX/TensorRT export & speed test
│
├── requirements.txt            # Python dependencies
├── README.md                   # This file
└── LICENSE                     # Optional license
```

---

## ⚡ Environment Setup

### 🧩 Requirements
- Python 3.10+
- PyTorch with CUDA support
- torchvision
- OpenCV
- mediapipe
- scikit-learn
- tqdm
- matplotlib
- seaborn
- numpy
- pillow

### 🧰 Installation

```bash
# Clone this repo
git clone https://github.com/<your-username>/Driver-Drowsiness-Detection.git
cd Driver-Drowsiness-Detection

# Create virtual environment
python -m venv venv
venv\Scripts\activate   # on Windows
# or
source venv/bin/activate  # on Linux/Mac

# Install dependencies
pip install -r requirements.txt
```

> For CUDA users, ensure PyTorch is installed with GPU support:
> ```bash
> pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
> ```

---

## 📓 Jupyter Notebooks Overview

| Notebook | Purpose |
|-----------|----------|
| **1_Data_Preparation.ipynb** | Loads and validates dataset structure, maps labels into binary classes (eyes & mouth). |
| **2_MultiHead_Training.ipynb** | Builds and trains the multi-head MobileNetV2 model with AMP and fine-tuning. Saves best checkpoints. |
| **3_MultiHead_Evaluation.ipynb** | Evaluates model on test set. Computes per-head metrics, fused F1, confusion matrices, ROC curves. |
| **4_Inference.ipynb** | Performs single image inference showing predicted probabilities for eyes and mouth. |
| **5_MultiHead_RealTime.ipynb** | Runs live webcam inference using Mediapipe for face detection. Displays FPS, confidence, and triggers sound alerts. |
| **6_Optimization.ipynb (optional)** | Exports model to ONNX/TensorRT for faster deployment and measures latency improvements. |

---

## 🧠 Model Training Highlights

1. **Stage 1:**  
   - Freeze backbone; train heads for 5 epochs.  
   - Focus on learning eye & mouth classification layers.

2. **Stage 2:**  
   - Unfreeze last few MobileNetV2 blocks; fine-tune for 8 epochs.  
   - Improve generalization and robustness to head movement.

3. **Metrics achieved:**  
   ```
   Eye F1: 0.82
   Mouth F1: 0.79
   Fused Recall: 0.93
   Fused F1: 0.85
   ```
   > Strong recall ensures the system rarely misses a drowsy driver.

---

## 🖥️ Running Real-Time Detection

After training and evaluation:

```bash
# Run real-time drowsiness detection
jupyter notebook notebooks/5_MultiHead_RealTime.ipynb
```

- The webcam feed opens.  
- You’ll see bounding boxes, “Drowsy”/“Alert” labels, and FPS.  
- A **beep alarm** sounds if drowsy for 10 consecutive frames.  
- Press **‘q’** to exit.

---

## 📊 Outputs & Results

### Training Metrics
- Saved in `outputs/multihead_training_history.json`
- Includes per-epoch loss, accuracy, and F1 for both heads.

### Evaluation Metrics
Example:
```
Eye:  Accuracy 0.89 | Recall 0.91
Mouth: Accuracy 0.87 | Recall 0.88
Fused: Accuracy 0.90 | Recall 0.93 | F1 0.85
```

### Real-Time Output
- FPS: ~60 (RTX 4050, 224×224 input)
- Stable detection with minimal lag.
- Robust to moderate head motion.

---

## 🔔 Alert Logic
```
If Eye_Closed OR Yawn detected → "Drowsy"
If "Drowsy" detected ≥ 10 consecutive frames → Trigger alarm (beep)
Else → "Alert"
```

This ensures a short blink doesn’t cause a false alarm.

---

## 🧩 Future Improvements
- Temporal modeling (CNN-LSTM or GRU for frame sequences)
- Landmark-based Eye Aspect Ratio (EAR) fusion
- Multi-camera driver monitoring (front + side)
- TensorRT deployment on Jetson Nano / Raspberry Pi

---

## 📄 License
This project is open-source under the **MIT License** — free to use, modify, and distribute.

---

## 💡 Credits
Developed by **Rohit** using:
- **PyTorch (CUDA)** for model training  
- **Mediapipe** for face detection  
- **OpenCV** for real-time visualization  
- **MobileNetV2** backbone for lightweight feature extraction  

---

## 🧭 Summary
**Driver Drowsiness Detection System**  
A real-time AI solution that uses facial cues (eyes & mouth) to prevent accidents due to fatigue —  
fast, accurate, and fully open-source.

> 🚀 Run it live. Save lives.
