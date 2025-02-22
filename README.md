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

A minimal example to showcase your work

```python
from amazing import amazingexample
imgs = amazingexample.demo()
for img in imgs:
    view(img)
```

### What to find where

Explain briefly what files are found where

```bash
repository
├── src                          ## source code of the package itself
├── scripts                      ## scripts, if needed
├── docs                         ## If needed, documentation   
├── README.md                    ## You are here
├── requirements.yml             ## If you use conda
```

<a name="installation"></a>

## 2. Installation

Provide sufficient instructions to reproduce and install your project. 
Provide _exact_ versions, test on CSIL or reference workstations.

```bash
git clone $THISREPO
cd $THISREPO
conda env create -f requirements.yml
conda activate amazing
```

<a name="repro"></a>
## 3. Reproduction
Demonstrate how your work can be reproduced, e.g. the results in your report.
```bash
mkdir tmp && cd tmp
wget https://yourstorageisourbusiness.com/dataset.zip
unzip dataset.zip
conda activate amazing
python evaluate.py --epochs=10 --data=/in/put/dir
```
Data can be found at ...
Output will be saved in ...

<a name="guide"></a>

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
For more information, see the following article about the dataset.
- ( https://www.medrxiv.org/content/10.1101/2024.10.07.24315039v1 )
- ( https://zenodo.org/records/14869398 )

<a name="citation"></a>

## 6. Citation

[1]M. Schuiveling, “Melanoma Histopathology Dataset with Tissue and Nuclei Annotations”. Zenodo, Oct. 01, 2024. doi: 10.5281/zenodo.14213079.
