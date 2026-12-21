# Brain Tumor Classification from MRI with Transfer Learning

Multi-class classification of **brain MRI scans into 15 classes** (14 tumor types plus normal tissue),
comparing four transfer-learning backbones with a CNN built from scratch, and testing how well the
models **generalise to an external dataset**.

> MSc Data Science, University of Milano-Bicocca, *Deep Learning* course (May 2026).
> Team project by **Beatrice Bigoni**, Tony Dawra and Dolores Margni.

## Approach

- **Data:** [Brain Tumor MRI Images (44 classes)](https://www.kaggle.com/datasets/fernando2rad/brain-tumor-mri-images-44c),
  T1, T1C+ and T2 sequences grouped into 15 classes. Split 80 / 12 / 8 (train / validation / test),
  images resized to 224×224.
- **Class balance:** light oversampling of minority classes and limited undersampling of majority
  classes (250 to 464 images per class), with rotation, flip and zoom augmentation.
- **Models:** EfficientNetB0 (full fine-tuning and a frozen backbone with a simplified head),
  EfficientNetB5, DenseNet121, and a custom 4-block CNN (1.2 M parameters).
- **Tuning:** Keras Tuner on the selected backbone (dropout, dense units, learning rate).
- **External validation:** the trained models are tested on a second, independent MRI dataset
  ([Brain Tumor MRI Dataset](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset)).

## Results (internal test set)

| Model | Parameters | Test accuracy | Macro F1 |
|---|---|---|---|
| **EfficientNetB5** | 29.0 M | **94.41%** | **0.920** |
| EfficientNetB0 | 4.4 M | 94.13% | 0.914 |
| DenseNet121 | 7.3 M | 93.01% | 0.913 |
| EfficientNetB0, frozen backbone | 4.2 M | 83.51% | 0.813 |
| Custom CNN | 1.2 M | 75.13% | 0.728 |

**Key finding:** EfficientNetB5 is best on the internal test set, but on the external dataset
**DenseNet121 generalises best** (89.5% accuracy on the second external test). The smaller model
seems less prone to learning dataset-specific patterns, so the best internal score does not
guarantee the best robustness under domain shift.

Full discussion in [`presentation/Brain_Tumor_Classification.pdf`](presentation/Brain_Tumor_Classification.pdf).

## Repository

```
brain-tumor-mri-classification/
├── brain_tumor_classification.ipynb   # data, models, comparison, tuning, external test
├── presentation/Brain_Tumor_Classification.pdf
├── presentation/final_run_notebook_export.pdf   # PDF export of the final Colab run
└── requirements.txt
```

## Run it

The notebook was developed on Google Colab with a GPU. Datasets are downloaded at run time with
`kagglehub` (a Kaggle account is needed); no images are stored in this repository.

```bash
pip install -r requirements.txt
jupyter notebook brain_tumor_classification.ipynb
```

Exact accuracies change from run to run (random splits, augmentation and GPU non-determinism).
The table reports the final run presented at the exam; the outputs saved in the notebook come from
an earlier run and will be updated.

## Skills shown

TensorFlow / Keras · transfer learning · CNNs · data augmentation · class imbalance ·
hyperparameter tuning (Keras Tuner) · model evaluation · external validation
