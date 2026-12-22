
from pathlib import Path
import joblib
import streamlit as st
import numpy as np
import cv2
from PIL import Image
from ultralytics import YOLO
from sklearn.metrics.pairwise import cosine_similarity

APP_DIR = Path(__file__).resolve().parent
PROJECT_DIR = APP_DIR.parent
OUTPUT_DIR = PROJECT_DIR / "Outputs"
WEIGHTS = PROJECT_DIR / "model" / "weights" / "best.pt"

st.set_page_config(page_title="AquaTriage AI", page_icon="🌊", layout="wide")
st.title("🌊 AquaTriage AI")
st.caption("River image detection and environmental document retrieval")
st.info(
    "This prototype detects visible floating waste and river vegetation. "
    "It does not measure chemical water quality or provide a certified pollution rating."
)

@st.cache_resource
def load_detector():
    if WEIGHTS.exists():
        return YOLO(str(WEIGHTS))
    return None

@st.cache_resource
def load_nlp():
    nlp_dir = PROJECT_DIR / "NLP" / "artifacts"

    vectorizer_path = nlp_dir / "environment_tfidf_vectorizer.joblib"
    matrix_path = nlp_dir / "environment_tfidf_matrix.joblib"
    chunks_path = nlp_dir / "environment_text_chunks.joblib"

    if all(p.exists() for p in [vectorizer_path, matrix_path, chunks_path]):
        return (
            joblib.load(vectorizer_path),
            joblib.load(matrix_path),
            joblib.load(chunks_path)
        )

    return None

tab_detect, tab_search, tab_about = st.tabs(
    ["Image Detection", "Environmental Search", "About"]
)

with tab_detect:
    st.subheader("Upload a river image")
    uploaded_image = st.file_uploader(
        "Choose JPG, JPEG or PNG", type=["jpg", "jpeg", "png"]
    )
    confidence = st.slider("Detection confidence", 0.05, 0.95, 0.25, 0.05)
    detector = load_detector()

    if uploaded_image is not None:
        pil_image = Image.open(uploaded_image).convert("RGB")
        st.image(pil_image, caption="Uploaded image", use_column_width=True)

        if detector is None:
            st.warning(
                "Trained YOLO weights were not found. Complete model training "
                "in the notebook before using image detection."
            )
        elif st.button("Analyze image"):
            image_array = np.array(pil_image)
            results = detector.predict(
                source=image_array, conf=confidence, verbose=False
            )
            plotted = results[0].plot()
            plotted_rgb = cv2.cvtColor(plotted, cv2.COLOR_BGR2RGB)
            st.image(plotted_rgb, caption="Detection result", use_column_width=True)

            boxes = results[0].boxes
            if boxes is not None and len(boxes) > 0:
                names = results[0].names
                detected = []
                for box in boxes:
                    class_id = int(box.cls.item())
                    detected.append({
                        "Detected class": names[class_id],
                        "Confidence": round(float(box.conf.item()), 3)
                    })
                st.dataframe(detected, use_container_width=True)
            else:
                st.info("No objects detected above the selected confidence threshold.")

with tab_search:
    st.subheader("Search environmental reference documents")
    query = st.text_input(
        "Ask about river plastics, litter monitoring or river restoration"
    )
    nlp = load_nlp()

    if st.button("Search documents"):
        if not query.strip():
            st.warning("Enter a search query.")
        elif nlp is None:
            st.warning(
                "NLP index not found. Run the environmental document indexing "
                "section in the notebook first."
            )
        else:
            vectorizer, matrix, chunks = nlp
            query_vector = vectorizer.transform([query])
            scores = cosine_similarity(query_vector, matrix).ravel()
            top_indices = np.argsort(scores)[::-1][:3]
            for rank, index in enumerate(top_indices, start=1):
                item = chunks[index]
                st.markdown(f"**{rank}. {item['source']}** — similarity {scores[index]:.4f}")
                st.write(item["text"])
                st.divider()



with tab_about:
    st.header("About AquaTriage AI")

    st.markdown('''
    ### Project Overview

    AquaTriage AI is an AI-powered environmental monitoring
    prototype designed to identify visible floating waste
    and river vegetation from river images.

    The system combines Computer Vision, Machine Learning,
    Deep Learning and Natural Language Processing (NLP)
    to support preliminary river pollution observation
    and environmental information retrieval.
    ''')

    st.divider()

    st.subheader("Project Objectives")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown('''
        - Detect floating waste in river images.
        - Identify visible river vegetation.
        - Localize detected objects using bounding boxes.
        ''')

    with col2:
        st.markdown('''
        - Retrieve relevant environmental information.
        - Apply AI techniques to environmental monitoring.
        - Provide an interactive dashboard for analysis.
        ''')

    st.divider()

    st.subheader("Technologies Used")

    tech1, tech2, tech3 = st.columns(3)

    with tech1:
        st.markdown('''
        **Programming & Data**
        - Python
        - NumPy
        - Pandas
        - OpenCV
        ''')

    with tech2:
        st.markdown('''
        **AI & Machine Learning**
        - YOLOv8
        - Random Forest
        - Support Vector Machine
        - Scikit-learn
        ''')

    with tech3:
        st.markdown('''
        **NLP & Dashboard**
        - TF-IDF
        - Cosine Similarity
        - Streamlit
        - Joblib
        ''')

    st.divider()

    st.subheader("System Modules")

    modules = [
        ("1. Image Detection",
         "Uses the trained YOLOv8 model to identify floating waste "
         "and river vegetation in uploaded images."),

        ("2. Traditional Machine Learning",
         "Uses Random Forest and Support Vector Machine to classify "
         "image feature records into object-count categories."),

        ("3. Environmental Document Retrieval",
         "Uses TF-IDF vectorization and cosine similarity to retrieve "
         "relevant passages from environmental reference documents."),

        ("4. Interactive Dashboard",
         "Provides image uploading, object detection, environmental "
         "document searching and project information.")
    ]

    for title, description in modules:
        with st.expander(title):
            st.write(description)

    st.divider()

    st.subheader("Model Evaluation")

    metric1, metric2, metric3 = st.columns(3)

    metric1.metric("YOLOv8 mAP50", "28.57%")
    metric2.metric("YOLOv8 Precision", "41.42%")
    metric3.metric("YOLOv8 Recall", "31.76%")

    st.caption(
        "YOLOv8 metrics are based on the held-out test dataset. "
        "Traditional ML models were evaluated separately."
    )

    st.divider()

    st.subheader("Limitations")

    st.warning('''
    - The prototype detects only two trained visual categories:
      floating waste and river vegetation.
    - Detection accuracy depends on image quality, lighting
      and object visibility.
    - The system does not measure chemical or biological
      water quality.
    - Document retrieval provides relevant passages, not
      independently verified AI-generated environmental advice.
    - The model is an academic prototype and is not a
      certified environmental assessment system.
    ''')

    st.divider()

    st.caption(
        "AquaTriage AI | Academic AIML Sprint 2 Project"
    )

