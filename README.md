# Nagyhazi_Sordinger

CSIRO Image2Biomass – Pasture biomass estimation from images
Course: Deep Learning a gyakorlatban Python és LUA alapon (BME, VITMAV45)

Team name: Sordinger

Members:
Bognár Adél (DRFALL),
Első Jázmin (D9RU5P),
Iván Bálint (A53I10),
Yu Lang Richard (TGB2J3)

Overview
This project predicts five pasture biomass quantities (in grams) from a single top-down photograph of a pasture plot:
Target	Description
Dry_Green_g:	green dry matter
Dry_Dead_g:	dead matter
Dry_Clover_g:	clover
GDM_g:	green dry matter (green + clover)
Dry_Total_g:	total dry biomass

Motivation
Measuring biomass by cutting, drying and weighing samples is slow and destructive. A model that estimates it from an image makes monitoring faster and repeatable. The task and data come from the CSIRO Image2Biomass Kaggle competition.
Repository contents
File	Description
nagyhazi_sordinger_final.ipynb:	The complete pipeline: data download, preprocessing, training, evaluation
DL_documentation_Sordinger.pdf:	Project documentation
README.md:	This file

How to run
The whole project is a single Jupyter notebook designed for Google Colab (a free T4 GPU is enough).
1.	Open the notebook in Google Colab.
2.	Select a GPU runtime: Runtime → Change runtime type → T4 GPU.
3.	Run the cells in order. The first cell downloads the dataset automatically from a public Google Drive folder and extracts it to data/, so no manual download or Kaggle account is needed.

Main settings (in the configuration cell):
Setting	Meaning
FAST	True: smaller images (224×448) and fewer epochs for quick experiments; False: full run with 300×600 images
SEED	fixes the train/validation/test split
ENSEMBLE_SEEDS	five seeds that vary initialisation, dropout and augmentation; predictions are averaged
USE_LOG	optional log(1+y) target transform; off by default (it reduced accuracy in our tests)

Dependencies: TensorFlow/Keras, NumPy, pandas, matplotlib (all available in Colab by default).
Pipeline
1.	Download the dataset archive from Google Drive and extract it to data/.
2.	Reshape train.csv from long to wide format (one row per image, five target columns) and shuffle with a fixed seed.
3.	Split 70% train / 20% validation / 10% test. The official test folder contains only one image, so the test set is carved out of the training data.
4.	Preprocess: standardise the targets using training statistics only; build tf.data pipelines with caching, shuffling, augmentation and prefetching.
5.	Train three model variants (see below), each with five seeds as an ensemble.
6.	Evaluate in grams on the test set and compare all models, including a naive "predict the training mean" baseline.
Dataset
•	Around 350 labelled pasture images, original resolution 1000×2000, resized to 300×600 (224×448 in FAST mode).
•	Pixel scaling: [0, 1] for the baseline CNN, [0, 255] for EfficientNetB2 (it normalises internally).
•	Augmentation (training only): random flips, brightness and contrast changes.
Models
Model	Description
Baseline CNN	4 convolutional blocks (32, 64, 128, 256 filters) → global average pooling → Dense(128) → 5 linear outputs
EfficientNetB2, frozen backbone	ImageNet-pretrained backbone used as a feature extractor; only the head is trained (learning rate 1e-3)
EfficientNetB2, fine-tuned	the top blocks are unfrozen and trained further (learning rate 1e-4)

The transfer learning head is Dense(128) → 5 linear outputs. Training uses EarlyStopping and ReduceLROnPlateau. EfficientNetB0 was also tested; B2 performed better.
The competition metric weights the targets unequally (0.1 for Green, Dead and Clover, 0.2 for GDM, 0.5 for Total), so a weighted Huber loss was used during training.
Results
Weighted R² on the test set (seed = 43, average of a 5-seed ensemble):
Model	Weighted R²
Naive (training mean)	0.211
Baseline CNN	0.730
EfficientNetB2, frozen	0.760
EfficientNetB2, fine-tuned	0.803

Per-target R² of the fine-tuned model:
Target	R²
Dry Green	0.778
Dry Dead	0.543
Dry Clover	0.558
GDM	0.742
Dry Total	0.754

Limitations and future work
•	Dry Dead and Dry Clover remain the hardest targets. Separate per-target normalisation helped only partially; a 3-output variant and the log(1+y) transform both performed worse than the final 5-output model.
•	The dataset is small (~350 images), and training was limited by time and compute (free Colab T4).
•	Possible next steps: other backbones, larger dense heads, stronger augmentation.
References
•	CSIRO Image2Biomass competition, Kaggle.
•	Tan, M. & Le, Q. (2019). EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks.
