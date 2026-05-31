<div align="center">

# 🍎 Apple Quality Inspection

**Real-time freshness detection from your webcam — runs entirely in the browser.**

<br />

[![License: MIT](https://img.shields.io/badge/License-MIT-2563eb?style=for-the-badge)](LICENSE)
[![TensorFlow.js](https://img.shields.io/badge/TensorFlow.js-4.22-FF6F00?style=for-the-badge&logo=tensorflow)](https://www.tensorflow.org/js)
[![ONNX Runtime](https://img.shields.io/badge/ONNX_Runtime-Web-005CED?style=for-the-badge)](https://onnxruntime.ai/)
[![YOLOv8](https://img.shields.io/badge/Detector-YOLOv8n-10b981?style=for-the-badge)](https://docs.ultralytics.com/)
[![Python](https://img.shields.io/badge/Training-Python_Keras-3776AB?style=for-the-badge&logo=python&logoColor=white)](src/)

<br />

[Features](#-features) ·
[Upcoming](#-upcoming-features) ·
[How it works](#-how-it-works) ·
[Quick start](#-quick-start) ·
[Models](#-models) ·
[Training](#-training-and-export-python) ·
[License](#-license)

</div>

---

## ✨ Overview

A browser-based dashboard that uses your webcam to detect apples in real time and classify each one as **fresh** or **rotten**.

> 🔒 **Privacy-first demo** — inference runs locally in the browser. No backend is required for the live inspection flow.

| | |
|---|---|
| 🎯 **Detect** | YOLOv8n finds apples in the camera feed |
| 🧠 **Classify** | MobileNetV2 CNN scores fresh vs rotten |
| 📊 **Track** | Stable IDs + smoothed labels on the dashboard |
| 📱 **Mobile** | Responsive UI with rear-camera support |

---

## 🚀 Features

| Feature | Description |
|---------|-------------|
| 🔍 **Live detection** | YOLOv8n on each frame; only COCO class `apple` (id **47**) is kept |
| 🥬 **Quality classification** | MobileNetV2-based CNN scores each 128×128 crop |
| 🎯 **Stable tracking** | IoU tracker + 20-frame probability smoothing per apple |
| 📈 **Dashboard metrics** | Totals, fresh/rotten counts, avg confidence, event log |
| 📱 **Mobile-friendly** | Frame skip, `playsinline`, environment camera preference |

---

## 🗺️ Upcoming features

> 🚧 **On the roadmap** — not yet shipped in the live webapp.

| Status | Feature | Details |
|:------:|---------|---------|
| 🔜 | **Multi-fruit inference** | Bananas, oranges, tomatoes, potatoes, and more. `train_cnn.py` already supports many classes under `dataset/Train`; the webapp still needs per-fruit filters, models, and mixed-basket UI. |
| 🔜 | **Detection results backend** | REST API to persist runs: timestamps, fruit type, fresh/rotten, confidence, optional snapshots, session summaries. Events fire when an object is confirmed (counts today live only in memory). |

---

## ⚙️ How it works

```mermaid
flowchart LR
    Cam["📷 Webcam"] --> YOLO["🔍 YOLOv8n TF.js"]
    YOLO --> Filter["🍎 Apple filter"]
    Filter --> Track["🎯 Box tracker"]
    Track --> Crop["✂️ 128×128 crop"]
    Crop --> CNN["🧠 Quality CNN ONNX"]
    CNN --> UI["📊 Overlay + dashboard"]

    style Cam fill:#eef2f7,stroke:#6b7280
    style YOLO fill:#dbeafe,stroke:#2563eb
    style Filter fill:#d1fae5,stroke:#10b981
    style Track fill:#fef3c7,stroke:#d97706
    style Crop fill:#ede9fe,stroke:#7c3aed
    style CNN fill:#fce7f3,stroke:#db2777
    style UI fill:#ecfdf5,stroke:#059669
```

<details>
<summary><strong>📋 Pipeline steps (click to expand)</strong></summary>

<br />

1. **Detection** — Frames resized to 640×640 → YOLOv8n (TensorFlow.js WebGL).
2. **Filtering** — Only apples (`classId === 47`).
3. **Tracking** — Bounding boxes matched across frames for stable IDs.
4. **Classification** — Crops resized to 128×128 → ONNX Runtime Web (WASM).
5. **Smoothing** — Class probabilities averaged over recent history before updating UI counts.

</details>

---

## 📁 Project structure

```
fruits_freshness_detector/
├── 🌐 webapp/                    # Browser app (static files)
│   ├── index.html               # Dashboard UI
│   ├── detector.js              # YOLOv8n wrapper
│   ├── tracker.js               # IoU box tracker
│   ├── pipeline.js              # Camera + inference loop
│   └── models/
│       ├── yolov8n_web_model/   # YOLO for TF.js
│       ├── apple_quality.onnx   # Fresh / rotten classifier
│       └── apple_tfjs/          # classes.json
├── 🐍 src/
│   ├── train_cnn.py             # Train MobileNetV2 (Keras)
│   └── export_apple_onnx.py     # Export → ONNX for webapp
└── 📦 dataset/                  # Training data (gitignored)
```

---

## 🏁 Quick start

The webapp is static HTML/JS. Serve `webapp/` over **HTTP(S)** so models load and the camera API works on mobile.

### 🐍 Option 1 — Python

```bash
cd webapp
python3 -m http.server 8000
```

Open **http://localhost:8000** → **Start Webcam** → allow camera access.

### 📦 Option 2 — Node.js

```bash
npx --yes serve webapp -p 8000
```

### 📱 Mobile / HTTPS

> ⚠️ Phones usually need **HTTPS** (or `localhost`) for `getUserMedia`.

- Tunnel to your dev server (e.g. [ngrok](https://ngrok.com/))
- Local TLS certificate
- Same-machine `localhost` when possible

If the camera fails: confirm HTTPS and browser camera permission.

---

## 🌐 Browser requirements

- ✅ Chromium, Firefox, or Safari with **WebGL** + **WebAssembly**
- ✅ Camera permission when prompted
- ✅ CDN access for TensorFlow.js & ONNX Runtime Web (jsDelivr in `index.html`)

---

## 🤖 Models

| Model | Role | Runtime | Path |
|:------|:-----|:--------|:-----|
| **YOLOv8n** | Object detection | TensorFlow.js (WebGL) | `webapp/models/yolov8n_web_model/` |
| **Apple quality CNN** | Fresh vs rotten | ONNX Runtime Web (WASM) | `webapp/models/apple_quality.onnx` |
| **Class labels** | `["fresh", "rotten"]` | JSON | `webapp/models/apple_tfjs/classes.json` |

> Input shape: **128 × 128 × 3** RGB, normalized to `[0, 1]`.

---

## 🐍 Training and export (Python)

Scripts live under `src/`. Use a virtual environment with TensorFlow and `tf2onnx`.

### Dependencies

```bash
python3 -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate
pip install tensorflow tf2onnx
```

### Dataset layout

`train_cnn.py` expects folders under `dataset/` (not committed):

```
dataset/
├── Train/
│   ├── freshapples/
│   ├── rottenapples/
│   └── ...              # one folder per class
└── Test/
    └── ...              # same class names as Train
```

The apple web classifier uses binary labels **fresh** / **rotten** (`export_apple_onnx.py`).

### Train (multi-class)

```bash
cd src
python train_cnn.py
```

Saves Keras under `src/models/` and TF.js artifacts to `webapp/models/cnn_tfjs/`.

### Export apple model → ONNX

Place weights at `src/models/apple_quality_model.keras`, then:

```bash
cd src
python export_apple_onnx.py
```

Writes `webapp/models/apple_quality.onnx` and updates `webapp/models/apple_tfjs/classes.json`.

---

## 🎛️ Configuration

| Setting | Value | File |
|---------|-------|------|
| Detection confidence | `0.25` | `webapp/detector.js` |
| Apple-only filter | `classId === 47` | `webapp/pipeline.js` |
| Tracker | `maxAge: 15`, `iouThreshold: 0.3` | `webapp/pipeline.js` |
| Mobile frame skip | Every 2nd frame (narrow / touch) | `webapp/pipeline.js` |

---

## 🩺 Troubleshooting

| Issue | What to try |
|-------|-------------|
| ⏳ “Loading models…” stuck | Network (CDN), browser console, `webapp/models/` paths |
| 📷 Camera blocked on phone | HTTPS + allow camera in browser settings |
| 🎲 Jittery / wrong labels | Better lighting, steady apples, retrain classifier |
| 🔥 High CPU on mobile | Expected with dual models; frame skip already enabled |

---

<div align="center">

## 📄 License

This project is licensed under the **MIT License** — see [LICENSE](LICENSE).

<br />

**Built with 🍎 for fast, local produce inspection**

</div>
