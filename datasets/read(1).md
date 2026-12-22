# AquaTriage AI – Dataset

## Dataset Information

**Dataset Name:** Floating Waste and Aquatic Vegetation Image Dataset from Turbid Rivers

**Source:** Mendeley Data – Version 2

**DOI:** 10.17632/j26w4m645z.2

**Licence:** Creative Commons Attribution 4.0 International (CC BY 4.0)

## Dataset Description

This dataset contains annotated RGB images collected from turbid river environments in Banjarmasin, South Kalimantan, Indonesia.

It is used in the AquaTriage AI project to train and evaluate an object-detection model for identifying two categories:

- `floating_waste`
- `river_vegetation`

The dataset contains 1,577 images with 5,792 annotated object instances in YOLO format.

## Dataset Distribution

| Dataset Split | Images |
|---|---:|
| Training | 1,104 |
| Validation | 315 |
| Testing | 158 |
| **Total** | **1,577** |

## Classes

| Class | Description |
|---|---|
| floating_waste | Visible floating waste and debris |
| river_vegetation | Vegetation visible in river images |

## Dataset Usage

The dataset is used for:

- Image dataset preparation and validation.
- YOLOv8n object detection and localization.
- Training, validation and testing.
- Evaluation using precision, recall, mAP50 and mAP50–95.

The annotation audit confirmed 5,792 valid bounding boxes, with zero malformed and zero out-of-bounds annotations.

## Download Dataset

The original dataset can be downloaded from:

[Mendeley Data – Floating Waste and Aquatic Vegetation Image Dataset](https://data.mendeley.com/datasets/j26w4m645z/2)

The original dataset archive is approximately 1.64 GB. It is maintained on Mendeley Data rather than uploaded to this GitHub folder.

## Important Note

This repository provides the dataset source information and documentation. The original dataset must be downloaded separately from Mendeley Data before reproducing the model-training workflow.

Please retain the dataset's original attribution and follow its CC BY 4.0 licence.