# Stop Sign Image Classifier

A computer vision project that detects stop signs in images using **PyTorch transfer learning** with a pretrained **ResNet-18** model. Built as a final assignment for an image-classification course and structured for a Jokwu-style autonomous-navigation use case.

## Project Overview

- **Task:** Binary image classification — `stop_sign` vs. `no_stop_sign`
- **Framework:** PyTorch / Torchvision
- **Model:** Pretrained ResNet-18 (ImageNet weights) with the final fully connected layer replaced for 2 classes
- **Strategy:** Freeze the pretrained feature extractor and train only the new classification head (1,026 trainable parameters)
- **Input pipeline:** Resize to 224×224, convert to tensor, normalize with ImageNet mean/std, plus training augmentation (random horizontal flip, rotation, color jitter)

## Results

From the executed notebook (CPU training, 10 epochs, batch size 32, Adam optimizer, CrossEntropyLoss, StepLR scheduler):

| Metric | Value |
|---|---|
| Training images | 400 (200 per class) |
| Validation images | 80 |
| Test images | 8 |
| Best validation accuracy | **90.0%** |
| Test accuracy | **87.5%** (7/8 correct) |
| Test loss | 0.2425 |

The training-loss curve decreased steadily from `0.7201` at epoch 1 to `0.2927` at epoch 10, with validation accuracy settling at around 90%.

## Repository Contents

- `Final_Project_Stop_Sign_Image_Classifier.ipynb` — fully executed notebook covering data loading, augmentation, transfer learning, training, evaluation, confusion matrix, prediction visualization, and model saving.
- `requirements.txt` — Python dependencies.
- `.gitignore` — excludes the dataset, virtual environment, and model weights.

## Getting Started

```bash
pip install -r requirements.txt
```

Arrange the dataset as:

```text
data/
  train/
    stop_sign/
    no_stop_sign/
  test/
    stop_sign/
    no_stop_sign/
```

Open the notebook in Jupyter/VS Code and run all cells.

## Notebook Structure

1. Setup and imports
2. Reproducibility and device selection
3. Dataset organization
4. Image transformations and augmentation
5. Data loading and inspection
6. Train/validation split
7. Transfer-learning model (ResNet-18)
8. Loss, optimizer, and learning-rate scheduler
9. Training and validation loop
10. Training-curve visualization
11. Test-set evaluation and confusion matrix
12. Prediction visualization
13. Saving model weights
14. Single-image prediction
15. Reflection questions

## Notes

- The notebook was executed with a public CV Studio stop/not-stop image dataset (200 training images per class, 4 test images per class).
- Pretrained ResNet-18 weights are downloaded automatically by Torchvision on first run.
- This project is for educational purposes and is not a validated autonomous-driving safety system.
