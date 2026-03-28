# HW1 Pipeline (Image Classification)

This repository contains the full training and inference pipeline for HW1.

## 1) Create Python environment (`hw1`, Python 3.11.15)

Using Conda:

```bash
conda create -n hw1 python=3.11.15 -y
conda activate hw1
pip install -r requirements.txt
```

## 2) Download and prepare data

1. Download the dataset from the course-provided source.
2. Extract it.
3. Place the extracted folders inside [data](data) so your structure is like:

```text
data/
	train/
	val/
	test/
```

## 3) Re-split train/val with ratio 9:1

Open and run all cells in [resplit_data.ipynb](resplit_data.ipynb).

This notebook creates:

- `data/resplited_train`
- `data/resplited_val`

with class-wise split ratio 90% train / 10% val.

## 4) First training stage

Run:

```bash
bash run_1.bash
```

## 5) Create pseudo labels for test data

After `run_1.bash` finishes, open and run all cells in [create_pseudo_label.ipynb](create_pseudo_label.ipynb).

This notebook generates pseudo labels from test images and writes pseudo-labeled data to `data/pseudo_test`.

## 6) Second training stage (advanced training)

Run:

```bash
bash run_2.bash
```

This stage trains 2 models with advanced techniques:

- `seresnextaa101d_32x8d`
- `seresnextaa101d_32x8d.sw_in12k_ft_in1k_288`

## 7) Ensemble and export final submission

Open and run all cells in [ensemble.ipynb](ensemble.ipynb).

Final output file:

- [experiments/ensembling/prediction.zip](experiments/ensembling/prediction.zip)

This zip contains `prediction.csv` in the correct submission format.
