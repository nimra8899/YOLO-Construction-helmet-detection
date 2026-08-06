# 🦺 Construction Helmet Detection

A computer vision project that detects safety helmets on construction sites using a custom-trained **YOLOv8** object detection model, served through an interactive **Streamlit** web app.

<!-- Add a screenshot at assets/demo.png, then uncomment the line below -->
<!-- ![Demo Screenshot](assets/demo.png) -->

---

## 📌 Overview

Construction site safety monitoring is a common real-world computer vision problem. This project trains a YOLOv8 model on the **Hard Hat Workers** dataset to detect heads/helmets in images and videos, then wraps the trained model in a simple, deployable web application.

The project is intentionally kept **simple and lightweight** — no databases, no authentication, no containers. Just a trained model and a clean inference app, ready to run locally or on Hugging Face Spaces.

---

## ✨ Features

- 🎯 Custom-trained YOLOv8 object detection model
- 📷 Image upload and detection
- 🎥 Video upload and frame-by-frame detection
- 🎚️ Adjustable confidence threshold
- ⬇️ Download annotated results (image or video)
- ⚡ Model loaded once and cached — fast, inference-only app
- 🧩 Clean, modular codebase (`src/detector.py`, `src/utils.py`, `src/visualization.py`)
- 🚀 Ready to deploy on Hugging Face Spaces

---

## 📁 Folder Structure

```
Construction-Helmet-Detection/
│
├── app.py                     # Streamlit web application
├── requirements.txt           # Python dependencies
├── README.md                  # Project documentation
├── .gitignore
├── best.pt                    # Trained YOLOv8 model weights
├── packages.txt                # System packages needed on Hugging Face Spaces
│
├── assets/
│   ├── demo.png                # App screenshot
│   └── banner.png               # Project banner
│
├── src/
│   ├── detector.py             # YOLOv8 inference wrapper
│   ├── utils.py                # Paths, constants, file helpers
│   └── visualization.py        # Result formatting helpers
│
├── dataset/
│   └── Hard Hat Workers.v14-raw_headclassonly.yolov8/
│       ├── data.yaml
│       ├── train/
│       ├── valid/
│       └── test/
│
├── notebook/
│   └── Yolo_Construction_helmet_detection.ipynb   # Training notebook (Colab)
│
└── outputs/
    ├── predictions/            # Saved detection images
    └── videos/                 # Saved detection videos
```

---

## 🛠️ Installation

```bash
# 1. Clone the repository
git clone https://github.com/<your-username>/Construction-Helmet-Detection.git
cd Construction-Helmet-Detection

# 2. Create a virtual environment (recommended)
python -m venv venv
source venv/bin/activate      # On Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt
```

Make sure `best.pt` (the trained model) is present in the project root before running the app.

---

## 🏋️ Training

Training is done separately in the provided Colab notebook — the app itself never trains the model.

1. Open `notebook/Yolo_Construction_helmet_detection.ipynb` in Google Colab.
2. Upload the dataset to your Google Drive as:
   ```
   MyDrive/Construction-Helmet-Detection/Hard Hat Workers.v14-raw_headclassonly.yolov8/
   ```
3. Run all cells. The notebook will:
   - Mount Google Drive
   - Copy the dataset locally for faster training
   - Train a `yolov8n` model
   - Evaluate the model (confusion matrix, metrics, sample predictions)
   - Save the resulting `best.pt` back to Google Drive
4. Download `best.pt` and place it in the project root, next to `app.py`.

---

## 🔍 Inference

### Run the app locally

```bash
streamlit run app.py
```

Then open the URL shown in the terminal (usually `http://localhost:8501`).

### What you can do in the app

- Upload an image or video
- Adjust the confidence threshold from the sidebar
- Click **Run Detection**
- View the annotated result and download it

---

## 🚀 Deployment (Hugging Face Spaces)

1. Create a new Space on [Hugging Face](https://huggingface.co/spaces) and choose the **Streamlit** SDK.
2. Push this repository to the Space (or connect it via GitHub).
3. Make sure the following files are present in the Space root:
   - `app.py`
   - `requirements.txt`
   - `packages.txt`
   - `best.pt`
   - `src/`
4. The Space will automatically install dependencies and run:
   ```bash
   streamlit run app.py
   ```

No additional configuration is required.

---

## 🖼️ Screenshots

| Image Detection | Video Detection |
|---|---|
| _placeholder — add a screenshot here_ | _placeholder — add a screenshot here_ |

---

## 🔮 Future Improvements

- Expand the dataset to detect additional PPE (vests, gloves, goggles)
- Add real-time detection via webcam
- Track detection statistics over time
- Experiment with larger YOLOv8 variants (`s`, `m`) for higher accuracy
- Add batch image processing

---

## 🧰 Technologies Used

- **Python**
- **PyTorch**
- **Ultralytics YOLOv8**
- **OpenCV**
- **Streamlit**
- **Hugging Face Spaces** (deployment)

---

## 📊 Dataset

This project uses the **Hard Hat Workers** dataset (`v14-raw_headclassonly`), a single-class object detection dataset used to detect heads on construction sites, commonly sourced from [Roboflow Universe](https://universe.roboflow.com/).

---

## 📄 License

This project is released under the [MIT License](https://opensource.org/licenses/MIT).
