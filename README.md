# Potato Leaf Disease Classification (CNN, TensorFlow/Keras)

A convolutional neural network built from scratch with TensorFlow/Keras that classifies potato leaf images into three classes: **Early Blight**, **Late Blight** and **Healthy**. The trained model is saved and can predict on new images without retraining.

## Dataset

- **Source:** PlantVillage dataset on Kaggle: https://www.kaggle.com/datasets/emmarex/plantdisease
- **Subset used:** only the three potato folders from the dataset:
  - `Potato___Early_blight`
  - `Potato___Late_blight`
  - `Potato___healthy`
- **Size:** 2,145 images in total, split into folders as follows:

| Split | Images |
|---|---|
| Training set | 1,716 |
| Testing set | 429 |

- A separate `single_prediction/` folder holds new images that were not part of training or testing, used for the final check.

Expected folder layout:

```
dataset/
├── training_set/
│   ├── Potato___Early_blight/
│   ├── Potato___Late_blight/
│   └── Potato___healthy/
├── testing_set/
│   ├── Potato___Early_blight/
│   ├── Potato___Late_blight/
│   └── Potato___healthy/
└── single_prediction/
    └── (new images, e.g. LB1.JPG)
```

Class labels (assigned alphabetically by Keras): `Early_blight = 0`, `Late_blight = 1`, `healthy = 2`.

## Approach

### 1. Pre-processing
Images are loaded with `ImageDataGenerator.flow_from_directory`:

- Resized to **64 x 64** pixels
- Pixel values rescaled to the 0-1 range (`rescale = 1/255`)
- Batch size of **32**, labels one-hot encoded (`class_mode = 'categorical'`)
- Data augmentation: shear (0.2), zoom (0.2) and horizontal flip, to reduce overfitting

### 2. Model architecture
A small sequential CNN:

| Layer | Details |
|---|---|
| Conv2D | 32 filters, 3x3, ReLU |
| MaxPooling2D | 2x2, stride 2 |
| Conv2D | 32 filters, 3x3, ReLU |
| MaxPooling2D | 2x2, stride 2 |
| Flatten | output size 6,272 |
| Dense | 128 units, ReLU |
| Dense (output) | 3 units, Softmax |

### 3. Training
- Optimizer: **Adam**
- Loss: **categorical cross-entropy**
- Metric: accuracy
- **100 epochs**, with the testing set used as validation data

### 4. Saving and prediction
- The model is saved as `potato_cnn.keras`.
- For inference, the model is loaded back, a new image is resized to 64x64, scaled by 1/255, and the model returns a probability for each of the three classes. The class with the highest probability is the prediction.

## Results

Final epoch (100/100):

| Metric | Training | Validation (testing set) |
|---|---|---|
| Accuracy | 99.83% | 96.50% |
| Loss | 0.0042 | 0.0902 |

The model was also tested on 6 new images that were not in the training or testing sets, and it predicted all 6 correctly. For example, a late blight leaf image was predicted as `Potato___Late_blight` with 100% confidence.

## Limitations and notes

- The gap between training accuracy (99.8%) and validation accuracy (96.5%) points to some overfitting after 100 epochs. No early stopping was used.
- The testing set was used as validation data during training, and the same augmentation (shear, zoom, flip) was applied to it, so the reported validation score is not from a fully clean, held-out test set.
- No confusion matrix or per-class precision/recall was computed.
- PlantVillage images are taken under controlled conditions (single leaf, plain background), so performance on real field photos may be lower.
- Six extra images is a very small sample, so that result is encouraging but not conclusive.

## Requirements

- Python 3.x
- TensorFlow / Keras
- NumPy
- Matplotlib

```
pip install tensorflow numpy matplotlib
```

## How to run

1. Download the dataset from the Kaggle link above and arrange the three potato folders into the layout shown earlier.
2. Open `modeling.ipynb` and run the cells in order: imports, pre-processing, model building, training, saving.
3. To predict on a new image, place it in `dataset/single_prediction/`, set its filename in the last cell and run it.

## Possible next steps

- Hold out a separate validation set and add early stopping
- Evaluate with a confusion matrix and classification report
- Try transfer learning (e.g. MobileNetV2) at a higher resolution
- Convert the model to TensorFlow Lite and build a mobile app
