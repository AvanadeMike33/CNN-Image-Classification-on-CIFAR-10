# CNN Image Classification on CIFAR-10


**Author:** Michele Giammarini

## Project Overview

This project investigates multiclass image classification using Convolutional Neural Networks (CNNs) implemented in PyTorch.

The objective is to evaluate how changing the learning rate affects training behavior, classification accuracy, and generalization.

Two CNN configurations are compared:

- Baseline CNN: Learning rate = 0.001
- Experimental CNN: Learning rate = 0.0005

The architecture and other major training parameters remain unchanged.

The focus is on controlled experimentation, model evaluation, and interpretation rather than maximizing classification accuracy.

## Dataset

**Dataset:** CIFAR-10

**Source:** University of Toronto

**Official website:**
https://www.cs.toronto.edu/~kriz/cifar.html

CIFAR-10 contains 60,000 color images distributed across 10 categories:

- Airplane
- Automobile
- Bird
- Cat
- Deer
- Dog
- Frog
- Horse
- Ship
- Truck

Each image has a resolution of 32 × 32 pixels.

### Dataset Split

| Subset | Images |
|---|---:|
| Training | 40,000 |
| Validation | 10,000 |
| Testing | 10,000 |
| Total | 60,000 |

The official CIFAR-10 test set is reserved for final evaluation.

Images are converted to PyTorch tensors and normalized using a mean and standard deviation of 0.5 for each RGB channel.

The dataset is downloaded automatically through Torchvision.

## Model Architecture

The baseline CNN contains:

1. Convolutional layer: 3 → 32 channels
2. ReLU activation
3. Max Pooling
4. Convolutional layer: 32 → 64 channels
5. ReLU activation
6. Max Pooling
7. Flatten layer
8. Fully connected layer: 4096 → 128
9. ReLU activation
10. Output layer: 128 → 10

**Total trainable parameters:** 545,098

The model produces raw logits for the 10 CIFAR-10 categories.

## Training Configuration

| Parameter | Baseline CNN | Experimental CNN |
|---|---|---|
| Framework | PyTorch | PyTorch |
| Optimizer | Adam | Adam |
| Learning rate | 0.001 | 0.0005 |
| Loss function | CrossEntropyLoss | CrossEntropyLoss |
| Batch size | 64 | 64 |
| Epochs | 10 | 10 |
| Architecture | BaselineCNN | BaselineCNN |

The only intended major experimental change is the learning rate.

The models were initialized separately. Identical initial weights and mini-batch ordering were not verified, which limits causal conclusions about the effect of the learning rate.

## Experimental Results

### Validation Performance

| Metric | Baseline CNN | Experimental CNN |
|---|---:|---:|
| Maximum validation accuracy | 70.71% | 71.24% |
| Final validation accuracy | 70.43% | 70.29% |
| Final validation loss | 1.0730 | 0.8964 |

### Test Performance

| Metric | Baseline CNN | Experimental CNN |
|---|---:|---:|
| Test accuracy | 70.72% | 69.76% |
| Test cross-entropy loss | 1.0871 | 0.9137 |

The baseline achieved 0.96 percentage points higher test accuracy.

The experimental configuration achieved a lower test cross-entropy loss by 0.1734.

These results demonstrate that lower classification loss does not necessarily correspond to higher classification accuracy.

## Training Behavior and Overfitting

The baseline training loss decreased from 1.4390 to 0.2981.

However, validation loss reached its minimum of 0.8460 at epoch 5 and increased to 1.0730 by epoch 10.

This behavior indicates overfitting.

The experimental model showed less pronounced validation-loss deterioration during the later epochs.

However, the reduced learning rate did not improve final test accuracy.

## Misclassification Analysis

The baseline CNN incorrectly classified several test images.

Observed examples include:

- Horse predicted as Deer
- Automobile predicted as Truck
- Airplane predicted as Ship

Visual similarity and the low resolution of CIFAR-10 images may contribute to classification errors.

These examples demonstrate the limitations of the CNN despite its reasonable overall accuracy.

## Limitations

The main limitations include:

- Low-resolution input images
- A relatively simple CNN architecture
- Training limited to 10 epochs
- Overfitting in the baseline configuration
- A single training run per configuration
- No repeated-seed uncertainty analysis
- Initial weights and mini-batch ordering not controlled identically
- Limited evidence of generalization beyond CIFAR-10

The results should not be interpreted as proof that changing the learning rate alone caused the observed performance differences.

## Ethical and Responsible Use

CIFAR-10 is a benchmark dataset and does not represent every real-world image classification scenario.

Model predictions may be unreliable when applied to images with different lighting conditions, resolutions, or object distributions.

The system should not be used in consequential applications without additional evaluation, uncertainty assessment, and appropriate human oversight.

## Future Improvements

Potential improvements include:

- Data augmentation
- Early stopping
- Dropout and regularization
- More advanced CNN architectures
- Repeated experiments with controlled random seeds
- Class-wise confusion matrix analysis
- Evaluation on out-of-distribution images

## Project Structure

```text
CNN-Image-Classification-on-CIFAR-10/
├── deep_learning.ipynb
├── module_summary.pdf
├── requirements.txt
├── README.md
└── .gitignore
```

The CIFAR-10 dataset is downloaded automatically and is not included in the Git repository.

## Installation and Reproducibility

Clone the repository:

```bash
git clone https://github.com/AvanadeMike33/CNN-Image-Classification-on-CIFAR-10.git
```

Navigate to the project directory:

```bash
cd CNN-Image-Classification-on-CIFAR-10
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Launch Jupyter Notebook:

```bash
jupyter notebook deep_learning.ipynb
```

Run the notebook cells sequentially.

Training time depends on the available hardware. The reported experiments were performed on CPU.

## Technologies

- Python
- PyTorch
- Torchvision
- NumPy
- Matplotlib
- Jupyter Notebook

## References

Krizhevsky, A. (2009). *Learning multiple layers of features from tiny images* [Technical report]. University of Toronto.

https://www.cs.toronto.edu/~kriz/learning-features-2009-TR.pdf

LeCun, Y., Bottou, L., Bengio, Y., & Haffner, P. (1998). Gradient-based learning applied to document recognition. *Proceedings of the IEEE, 86*(11), 2278–2324.

https://doi.org/10.1109/5.726791

PyTorch Contributors. (n.d.). *PyTorch documentation*.

https://pytorch.org/docs/stable/index.html

## Author

**Michele Giammarini**

