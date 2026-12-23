# AquaTriage AI
### AI-Based River Waste Detection and Environmental Monitoring System

AquaTriage AI is an AI-based environmental monitoring prototype developed to identify **visible floating waste and river vegetation** from environmental images. It integrates Computer Vision, Traditional Machine Learning, Deep Learning and Natural Language Processing into an interactive Streamlit dashboard.

The project demonstrates how AI and image-processing techniques can support visual river observation, identify objects and provide access to relevant environmental reference information.

## Problem Statement

Manual examination of river images can be time-consuming, particularly when images contain multiple objects or when floating waste and river vegetation appear similar.

AquaTriage AI addresses this challenge by combining image processing and AI techniques to detect and locate visible objects, compare machine-learning classification approaches and retrieve relevant information from environmental reference documents.

## Project Objectives

- Identify and locate floating waste and river vegetation in images.
- Apply image denoising, CLAHE contrast enhancement and Canny edge detection.
- Develop and compare Random Forest and Support Vector Machine (SVM) models.
- Train and evaluate a YOLOv8n object-detection model.
- Retrieve relevant information from environmental reference PDFs using TF-IDF.
- Develop an interactive dashboard using Streamlit.

## Dataset Description

**Dataset Name:** Floating Waste and Aquatic Vegetation Image Dataset from Turbid Rivers  
**Source:** [Mendeley Data – Version 2](https://data.mendeley.com/datasets/j26w4m645z/2)  
**DOI:** [10.17632/j26w4m645z.2](https://doi.org/10.17632/j26w4m645z.2)  
**Licence:** Creative Commons Attribution 4.0 International (CC BY 4.0)

The dataset contains 1,577 annotated images collected from turbid river environments in Banjarmasin, Indonesia. It includes two object classes:

- `floating_waste`
- `river_vegetation`

### Dataset Distribution

| Split | Images | Floating Waste | River Vegetation |
|---|---:|---:|---:|
| Training | 1,104 | 2,054 | 1,744 |
| Validation | 315 | 1,015 | 204 |
| Testing | 158 | 649 | 126 |
| **Total** | **1,577** | **3,718** | **2,074** |

The annotation validation confirmed **5,792 valid bounding boxes**, with zero malformed and zero out-of-bounds annotations.

The dataset is organised into training, validation and testing folders with YOLO-format annotations and a `data.yaml` configuration file.

## Tools and Technologies

| Category | Technologies |
|---|---|
| Programming Language | Python 3.12.4 |
| Deep Learning | PyTorch, YOLOv8n |
| Model Framework | Ultralytics |
| Computer Vision | OpenCV |
| Traditional Machine Learning | Scikit-learn |
| ML Algorithms | Random Forest, SVM |
| NLP | TF-IDF |
| Data Processing | NumPy, Pandas |
| Visualisation | Matplotlib |
| Dashboard | Streamlit |
| Development Tools | VS Code, Anaconda |

**Development Environment:** Windows 11, PyTorch 2.6.0+cu126, Ultralytics 8.4.236 and NVIDIA GeForce RTX 3050 Laptop GPU (4 GB).

## Project Workflow

1. **Dataset Preparation:** Organise images and annotations into training, validation and testing splits. Validate image-label consistency and bounding boxes.
2. **Computer Vision:** Apply denoising, CLAHE contrast enhancement and Canny edge detection.
3. **Traditional Machine Learning:** Extract image features and train Random Forest and SVM classification models.
4. **Deep Learning:** Train YOLOv8n to detect and locate floating waste and river vegetation.
5. **Natural Language Processing:** Extract text from environmental reference PDFs, create searchable passages and apply TF-IDF.
6. **Dashboard Development:** Integrate image detection, detection results, document search and project information using Streamlit.

## Implementation and Results

### 1. Computer Vision

Three image-processing techniques are implemented:

- **Image Denoising:** Reduces unwanted noise and improves image clarity.
- **CLAHE:** Enhances local contrast and makes image details easier to examine.
- **Canny Edge Detection:** Identifies significant edges and object boundaries.

### 2. Traditional Machine Learning

Random Forest and Support Vector Machine (SVM) are trained using extracted image features.

The classification experiment uses three object-count proxy categories: low, medium and high. These categories are not direct measurements of pollution severity.

| Model | Accuracy | Macro Precision | Macro Recall | Macro F1 |
|---|---:|---:|---:|---:|
| Random Forest | 67.87% | 64.33% | 65.38% | 64.63% |
| SVM | 60.63% | 60.83% | 59.20% | 56.94% |

Random Forest performed better than SVM in this experiment, particularly in accuracy, macro recall and macro F1.

### 3. Deep Learning – YOLOv8n

YOLOv8n was used for object detection and localization.

**Training Configuration:**

| Parameter | Value |
|---|---|
| Model | YOLOv8n |
| Initial Weights | yolov8n.pt |
| Epochs | 50 |
| Image Size | 512 × 512 |
| Batch Size | 2 |
| Training Data | 100% |
| Device | NVIDIA GPU |
| Training Images | 1,104 |
| Validation Images | 315 |
| Testing Images | 158 |

**Held-out Test Results:**

| Evaluation Metric | Result |
|---|---:|
| Precision | 41.42% |
| Recall | 31.76% |
| mAP50 | 28.57% |
| mAP50–95 | 8.82% |

**Class-wise Detection Results:**

| Class | Objects | Precision | Recall | mAP50 | mAP50–95 |
|---|---:|---:|---:|---:|---:|
| Floating Waste | 649 | 0.478 | 0.413 | 0.374 | 0.110 |
| River Vegetation | 126 | 0.350 | 0.222 | 0.197 | 0.066 |

The model achieved measurable detection on the held-out test set, although further improvement is needed, particularly for river vegetation and bounding-box localization.

A sample prediction on `FOTO_0002.jpg` successfully detected two floating-waste objects.

### 4. Natural Language Processing – Environmental Document Search

The NLP component provides searchable environmental information using three reference PDF documents stored in the project:

1. `CPBR_INDIA.pdf`
2. `marine_litter_monitoring2_EN.pdf`
3. `MPRL.pdf`

**Implementation Workflow:**

- Load the environmental reference PDFs.
- Extract and prepare document text.
- Divide the extracted text into searchable passages.
- Apply TF-IDF vectorization using unigrams and bigrams.
- Compare user queries with indexed passages.
- Retrieve and display relevant text passages.

**NLP Implementation Summary:**

| Component | Result |
|---|---|
| Reference Documents | 3 PDFs |
| Text Chunks | 759 |
| TF-IDF Matrix | 759 × 12,000 |
| Text Features | Unigrams and Bigrams |
| Retrieval Method | TF-IDF Similarity |

The NLP module retrieves passages based on textual similarity. It does not independently verify facts or generate answers.


## Live Deployment

AquaTriage AI is deployed using **Streamlit Community Cloud**, allowing users to access and interact with the environmental monitoring dashboard directly through a web browser.

**Access the Live Application:** [AquaTriage AI – Live Dashboard](https://aquatriage-ai.streamlit.app/)

The deployed application provides the following functionalities:

- **Image Detection:** Upload river images to detect and locate floating waste and river vegetation using the trained YOLOv8n model.
- **Detection Results:** View annotated images, detected object classes and confidence scores.
- **Environmental Document Search:** Retrieve relevant information from environmental reference documents using TF-IDF vectorization and cosine similarity.
- **Project Information:** Explore the project overview, technologies, system modules and evaluation results.

**Deployment Platform:** Streamlit Community Cloud

**Inference Environment:** CPU-based cloud execution

**Framework:** Streamlit

## Dashboard Preview

The Streamlit dashboard integrates the main project components into a user-friendly interface.

### Dashboard Home
![AquaTriage AI Dashboard Home](Dashboard/visuals/dashboardhome.png)

### Image Detection
![AquaTriage AI Image Detection](Dashboard/visuals/image_detection.png)

### Detection Details
![AquaTriage AI Detection Details](Dashboard/visuals/detection_detailssample.png)

### Environmental Document Search
![AquaTriage AI Environmental Search](Dashboard/visuals/environmental_search.png)

### About Page
![AquaTriage AI About Page](Dashboard/visuals/about_page.png)

## Project Folder Structure

```text
Sprint 2 AquaTriage AI/
│
├── Dataset/
│   ├── train/
│   │   ├── images/
│   │   └── labels/
│   ├── val/
│   │   ├── images/
│   │   └── labels/
│   ├── test/
│   │   ├── images/
│   │   └── labels/
│   ├── data.yaml
│   └── rename_manifest.csv
│
├── notebooks/
│   └── AquaTriage_AI_Sprint2.ipynb
│
├── model/
│   ├── weights/
│   │   ├── yolov8n.pt
│   │   ├── best.pt
│   │   └── last.pt
│   ├── random_forest_image_baseline.joblib
│   ├── svm_image_baseline.joblib
│   └── traditional_ml_feature_columns.joblib
│
├── NLP/
│   ├── artifacts/
│   │   ├── environment_text_chunks.joblib
│   │   ├── environment_tfidf_matrix.joblib
│   │   └── environment_tfidf_vectorizer.joblib
│   │
│   └── guidline documents/
│       ├── CPBR_INDIA.pdf
│       ├── marine_litter_monitoring2_EN.pdf
│       └── MPRL.pdf
│
├── Results/
│   ├── predictions/
│   │   └── test_image_example/
│   ├── yolo_runs/
│   ├── computer_vision_edges.png
│   ├── computer_vision_enhancement.png
│   ├── traditional_ml_confusion_matrices.png
│   ├── traditional_ml_results.csv
│   └── project_evaluation_summary.csv
│
├── Dashboard/
│   ├── app.py
│   ├── project_metadata.json
│   └── visuals/
│       ├── about_page.png
│       ├── analysed_imagesample.png
│       ├── dashboardhome.png
│       ├── detection_detailssample.png
│       ├── environmental_search.png
│       └── image_detection.png
│
├── Documents/
│   └── AquaTriage_AI_Presentation.pdf
│
├── .gitignore
├── .gitattributes
├── requirements.txt
└── README.md
```

## Repository Branches

This repository contains two branches maintained for project development and deployment.

### Main Branch (`main`)

The `main` branch contains the complete AquaTriage AI project, including:

- Full annotated image dataset.
- Jupyter Notebook and model training workflow.
- YOLOv8n trained model weights.
- Traditional Machine Learning models.
- NLP reference documents and saved artifacts.
- Streamlit dashboard source code.
- Evaluation results and project documentation.

### Deployment Branch (`streamlit-deploy`)

The `streamlit-deploy` branch contains the deployment-ready version of the application.

- Excludes the original training dataset to reduce repository size.
- Includes trained model weights and NLP artifacts required for inference.
- Uses CPU-only PyTorch for cloud execution.
- Includes additional Linux system dependencies required for Streamlit Community Cloud.

The `main` branch preserves the complete development and training implementation, while the `streamlit-deploy` branch is maintained for cloud deployment.

## Installation and Execution

### 1. Create the Python Environment

Create and activate a Python 3.12 environment:

```bash
conda create -n aquatriage python=3.12.4
conda activate aquatriage
```

### 2. Install Required Dependencies

Install the project dependencies from the root directory:

```bash
python -m pip install -r requirements.txt
```

The `main` branch uses PyTorch 2.6.0 with CUDA 12.6 for local model training on compatible NVIDIA GPUs.

The `streamlit-deploy` branch uses CPU-only PyTorch for Streamlit Community Cloud deployment and inference. GPU acceleration is not required for the deployed application.

### 3. Run the Streamlit Dashboard

Ensure the trained model weights and NLP artifacts are available in their respective folders.

Execute the following command from the project root:

```bash
python -m streamlit run Dashboard/app.py
```

Open the local URL displayed in the terminal to access the dashboard.

### 4. Open the Jupyter Notebook

Open `notebooks/AquaTriage_AI_Sprint2.ipynb` using VS Code or Jupyter Notebook to explore the implementation, training process, experiments and evaluation results.

## Limitations

- The detector is trained for only two visual object classes: floating waste and river vegetation.
- The prototype does not measure pH, dissolved oxygen, BOD, COD, toxic substances or other laboratory water-quality parameters.
- It does not provide official pollution-severity or regulatory classification.
- Traditional ML low, medium and high categories are object-count proxies, not actual pollution measurements.
- Detection performance depends on image quality, lighting, water conditions and dataset coverage.
- NLP retrieval identifies textually similar passages and does not independently verify their accuracy.
- The system is an academic prototype, not a certified environmental monitoring authority system.

## Future Enhancements

- Expand the dataset with more diverse river images and environmental conditions.
- Improve model performance through augmentation and additional model tuning.
- Explore real-time object detection using live cameras and video.
- Integrate GIS information when reliable geographical data are available.
- Incorporate environmental sensors for direct water-quality measurements.
- Improve NLP retrieval with additional documents and semantic search techniques.

## Project Documentation

The project presentation is available in the `Documents/` folder.

[View AquaTriage AI Project Presentation](Documents/AquaTriage_AI_Presentation.pdf)

The Jupyter Notebook contains the implementation workflow, while the `Results/` folder stores model evaluation summaries, confusion matrices, computer-vision outputs and YOLO training artifacts.

## Dataset Citation

Radam, I. F., et al. (2026). *Floating Waste and Aquatic Vegetation Image Dataset from Turbid Rivers* (Version 2). Mendeley Data.

https://doi.org/10.17632/j26w4m645z.2

The dataset is distributed under the Creative Commons Attribution 4.0 International (CC BY 4.0) licence. Appropriate attribution must be retained when using or redistributing the dataset.

## Author

**NEHA SHRUTHI U**

- **Student ID:** AF05308253
- **Organization:** Anudip Foundation
- **Course:** AIML
- **Batch Code:** ANP-D7444
- **Academic Year:** 2026–2027

---

AquaTriage AI demonstrates the integration of Computer Vision, Traditional Machine Learning, Deep Learning and Natural Language Processing for image-based river waste detection and environmental observation.
