# PUMA-Net: Panoptic segmentation of nUclei and tissue in advanced MelanomA Network
This repository is a template for your CMPT 419 course project.
Replace the title with your project title, and **add a snappy acronym that people remember (mnemonic)**.

Advanced melanoma treatment depends on immune checkpoint inhibitors, but many patients do not respond, partly due to subjective Tumor-infiltrating lymphocytes (TIL) scoring. An accurate deep learning model for nuclei and tissue segmentation can improve biomarker analysis and therapy prediction.

## Important Links

| [Timesheet](https://1sfu-my.sharepoint.com/:x:/g/personal/hamarneh_sfu_ca/EQkU-4HHA05MnApU__ncnDwBfN_nO3Sfw58J7KZyEdncFg?e=EKbKog) | [Slack channel](https://app.slack.com/client/T0866LNE29J/C08667EUF70) | [Project report](https://www.overleaf.com/project/676b8242fda2f6808e69c0ae) |
|-----------|---------------|-------------------------|


- Timesheet: Link your timesheet (pinned in your project's Slack channel) where you track per student the time and tasks completed/participated for this project/
- Slack channel: Link your private Slack project channel.
- Project report: Link your Overleaf project report document.


## Video/demo/GIF
Record a short video (1:40 - 2 minutes maximum) or gif or a simple screen recording or even using PowerPoint with audio or with text, showcasing your work.


## Table of Contents
1. [Demo](#demo)

2. [Installation](#installation)

3. [Reproducing this project](#repro)

4. [Guidance](#guide)

5. [Dataset Information](#dataset)

6. [Citations](#citation)


<a name="demo"></a>

## 1. Example demo

Example of training code and output of nuclei segmentation:

<video controls src="Screen Recording 2025-04-11 at 8.18.05 PM.mov" title="nuclei segmentation"></video>

### What to find where

Explain briefly what files are found where

```bash
repository
├── src/                       # Source code directory containing everything
│   ├── amazing/               # Project package code
│   ├── checkpoints/           # Saved model states
│   ├── data/                  # Raw data storage
│   ├── datasets/              # Training/validation/test data splits
│   ├── detectron2/            # Detectron2 configuration
│   ├── MONAI_data/            # Processed data for MONAI
│   │   ├── images/                # Original TIF images
│   │   ├── nuclei_labels/         # Nuclei segmentation masks
│   │   ├── tissue_labels/         # Tissue segmentation masks
│   │   ├── panoptic_labels/       # Combined masks
│   │   └── previews/              # Visualization outputs
│   ├── output_maskrcnn/       # Detectron2 nuclei segmentation outputs
│   ├── output_npy/            # NumPy arrays for model training
│   ├── create_monai_dataset.py    # Converts GeoJSON to MONAI masks
│   ├── Data_Information.py        # Dataset statistics
│   ├── nuclei_segmentation.py     # Mask R-CNN for nuclei segmentation
│   ├── overlay.py                 # Visualization tool for overlays
│   ├── panoptic_dataset.py        # Creates combined dataset
│   ├── run.py                     # Main execution script
│   ├── tissue_segmentation.py     # SwinUNETR for tissue segmentation
│   ├── visualization.py           # Metrics and result visualization
│   └── image.png                  # Sample result image
├── .gitignore                 # Git ignore file
├── LICENSE                    # Project license
├── miniconda.exe              # Miniconda installer
├── README.md                  # You are here
└── requirements.yml           # Python dependencies
```

<a name="installation"></a>

## 2. Installation

The code requires Python 3.10 and conda is used to install all required packages:
```bash
# Check conda is installed
conda --version

# Create the environment
conda env create -f requirements.yml

# Activate the environment
conda activate melanoma-panotic-env
```

<a name="repro"></a>
## 3. Reproduction
```bash
# 1. Create data directory
mkdir -p src/data && cd src/data

# 2. Download dataset from Zenodo
wget https://zenodo.org/records/14869398/files/01_training_dataset_geojson_nuclei.zip?download=1 -O 01_training_dataset_geojson_nuclei.zip
wget https://zenodo.org/records/14869398/files/01_training_dataset_geojson_tissue.zip?download=1 -O 01_training_dataset_geojson_tissue.zip
wget https://zenodo.org/records/14869398/files/01_training_dataset_tif_ROIs.zip?download=1 -O 01_training_dataset_tif_ROIs.zip

# 3. Extract datasets
unzip 01_training_dataset_tif_ROIs.zip
unzip 01_training_dataset_geojson_nuclei.zip
unzip 01_training_dataset_geojson_tissue.zip

# 4. Create and activate environment
conda env create -f requirements.yml
conda activate melanoma-panoptic-env

# 5. Create MONAI dataset
python create_monai_dataset.py

# 6. Create Panoptic dataset
python panoptic_dataset.py

# 7. Train nuclei segmentation model
python nuclei_segmentation.py

# 8. Train tissue segmentation model
python tissue_segmentation.py

# 9. Visualize results
python visualization.py
```
Data can be found at src/data or [manually download](https://zenodo.org/records/14869398) and add to src/data
Output will be saved in all other folders but data (eg. MONAI_data, output_npy, etc)

![alt text](image.png)

## 4. Guidance

- Use [git](https://git-scm.com/book/en/v2)
    - Do NOT use history re-editing (rebase)
    - Commit messages should be informative:
        - No: 'this should fix it', 'bump' commit messages
        - Yes: 'Resolve invalid API call in updating X'
    - Do NOT include IDE folders (.idea), or hidden files. Update your .gitignore where needed.
    - Do NOT use the repository to upload data
- Use [VSCode](https://code.visualstudio.com/) or a similarly powerful IDE
- Use [Copilot for free](https://dev.to/twizelissa/how-to-enable-github-copilot-for-free-as-student-4kal)
- Sign up for [GitHub Education](https://education.github.com/) 


<a name="dataset"></a>

## 5. Dataset
We use the Melanoma Histopathology Dataset with Tissue and Nuclei Annotations:

500+ regions of interest (ROIs) from H&E-stained whole slide images
High-resolution TIF images
GeoJSON annotations for:

Nuclei (tumor, lymphocytes, plasma cells, etc.)
Tissue regions (tumor, stroma, epidermis, etc.)

The dataset is available on Zenodo: https://zenodo.org/records/14869398
Data preprocessing includes:

Converting GeoJSON annotations to pixel masks
Creating instance masks for nuclei
Creating semantic masks for tissues
Generating training, validation, and test splits (70%/15%/15%)

<a name="citation"></a>

## 6. Citation

[1]M. Schuiveling, “Melanoma Histopathology Dataset with Tissue and Nuclei Annotations”. Zenodo, Oct. 01, 2024. doi: 10.5281/zenodo.14213079.
