# NYCU Selected Topics in Visual Recognition using Deep Learning 2026 HW1

- Student ID: 314540017
- Name: Dinh-Hung Le

## Introduction
This repository contains the full training and inference pipeline for HW1.

## Enviroment setup

Using Conda:

```bash
conda create -n hw1 python=3.11.15 -y
conda activate hw1
pip install -r requirements.txt
```

## Usage

1. Download the dataset, extract it, and place it in the `data` directory.
2. Run `resplit_data.ipynb` to re-split train and validation data with a 9:1 ratio.
3. Run `run_1.bash`. After it finishes, run `create_pseudo_label.ipynb` to generate pseudo labels for the test data.
4. Run `run_2.bash` to train two models, `seresnextaa101d_32x8d` and `seresnextaa101d_32x8d.sw_in12k_ft_in1k_288`, with advanced techniques.
5. Run `ensemble.ipynb`. The final result is saved at `experiments/ensembling/prediction.zip`.


## Performance Snapshot

![alt text](assets/image.png)
