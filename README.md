# Food Image Classifier: CNN from Scratch vs. Transfer Learning

Classifies photos of **pizza, steak, and sushi** (Kaggle `pizza-steak-sushi`, 300 images: 225 train / 75 test) with TensorFlow/Keras. Final project for Advanced Machine Learning, Hult International Business School (Spring 2026).

## What I did
1. **Baseline CNN from scratch**: 3 convolution + max-pooling blocks, dense head with dropout, Adam, 5 epochs, images resized to 128x128.
2. **Regularized CNN**: data augmentation (flip, rotation, zoom), batch normalization, 60% dropout, lower learning rate, early stopping.
3. **Transfer learning**: frozen MobileNetV2 (pre-trained on ImageNet) with a new classification head.

## Results (test set, 75 images)

| Model | Test accuracy |
|---|---|
| Baseline CNN (from scratch) | 46.7% |
| Regularized CNN (augmentation + batch norm) | 36.0% |
| **MobileNetV2 transfer learning** | **88.0%** |

Random guessing is 33%.

## What I learned
- With only 225 training images, a CNN trained from scratch barely beats chance. Adding regularization did not fix this: validation loss rose from the first epoch, so early stopping kept the epoch-1 weights. The problem was not the settings but the amount of data.
- Reusing features learned on ImageNet solved it: MobileNetV2 reached 88% after 10 epochs while training only the final layers.

## Run it
Open `food_image_classifier.ipynb` in Google Colab (GPU recommended). The first cell downloads the dataset with `kagglehub`.

**Stack:** Python, TensorFlow/Keras, MobileNetV2, kagglehub, matplotlib
