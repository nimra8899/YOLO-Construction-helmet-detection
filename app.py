import os
import uuid
import cv2
import streamlit as st
from ultralytics import YOLO

# -----------------------------
# Page Config
# -----------------------------
st.set_page_config(
    page_title="Construction Helmet Detection",
    page_icon="🦺",
    layout="wide"
)

st.title("🦺 Construction Helmet Detection")
st.write("Upload an image and detect construction helmets using your trained YOLO model.")

# -----------------------------
# Create folders
# -----------------------------
UPLOAD_FOLDER = "uploads"
OUTPUT_FOLDER = "outputs"

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(OUTPUT_FOLDER, exist_ok=True)

# -----------------------------
# Load YOLO Model
# -----------------------------
@st.cache_resource
def load_model():
    return YOLO("best.pt")

model = load_model()

# -----------------------------
# Confidence Slider
# -----------------------------
confidence = st.slider(
    "Confidence Threshold",
    min_value=0.10,
    max_value=0.95,
    value=0.25,
    step=0.05,
)

# -----------------------------
# Upload Image
# -----------------------------
uploaded_file = st.file_uploader(
    "Upload an Image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    # Save uploaded image
    unique_name = str(uuid.uuid4())[:8] + "_" + uploaded_file.name
    image_path = os.path.join(UPLOAD_FOLDER, unique_name)

    with open(image_path, "wb") as f:
        f.write(uploaded_file.getbuffer())

    st.subheader("Original Image")
    st.image(image_path, use_container_width=True)

    if st.button("🚀 Detect Helmet"):

        with st.spinner("Running Detection..."):

            # Read Image
            image = cv2.imread(image_path)

            # Run YOLO
            results = model.predict(
                source=image,
                conf=confidence,
                verbose=False
            )

            result = results[0]

            # Draw Boxes
            annotated = result.plot()

            # Save Result
            output_name = "result_" + unique_name
            output_path = os.path.join(OUTPUT_FOLDER, output_name)

            cv2.imwrite(output_path, annotated)

        st.success("Detection Completed!")

        # Show Result
        st.subheader("Detected Image")
        st.image(
            cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB),
            use_container_width=True,
        )

        # -----------------------------
        # Detection Summary
        # -----------------------------
        st.subheader("Detection Summary")

        if len(result.boxes) == 0:
            st.warning("No objects detected.")

        else:

            summary = {}

            for box in result.boxes:

                class_id = int(box.cls[0])
                class_name = model.names[class_id]

                summary[class_name] = summary.get(class_name, 0) + 1

            for name, count in summary.items():
                st.write(f"**{name} : {count}**")

            st.write("---")

            st.subheader("Detection Details")

            for i, box in enumerate(result.boxes):

                class_id = int(box.cls[0])
                class_name = model.names[class_id]
                confidence_score = float(box.conf[0])

                st.write(
                    f"{i+1}. **{class_name}** | Confidence: {confidence_score:.2f}"
                )

        # -----------------------------
        # Download Button
        # -----------------------------
        with open(output_path, "rb") as file:
            st.download_button(
                "⬇ Download Result",
                data=file,
                file_name=output_name,
                mime="image/jpeg",
            )