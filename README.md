EuroSAT Land Classification using CNN

This project implements a Convolutional Neural Network (CNN) from scratch for satellite image classification using the EuroSAT dataset.

The model classifies RGB satellite images into 10 land cover categories using a custom-built deep learning architecture designed and trained without transfer learning.

Dataset

Dataset: EuroSAT RGB
Number of classes: 10

Classes:

AnnualCrop

Forest

HerbaceousVegetation

Highway

Industrial

Pasture

PermanentCrop

Residential

River

SeaLake

All images are resized to 64x64 and normalized before training.

Model Architecture (Built from Scratch)

A refined 4-block CNN architecture was designed and optimized:

Block 1:

Conv2D (32 filters)

BatchNormalization

ReLU

Conv2D (32 filters)

BatchNormalization

ReLU

MaxPooling

Block 2:

Conv2D (64 filters)

BatchNormalization

ReLU

Conv2D (64 filters)

BatchNormalization

ReLU

MaxPooling

Block 3:

Conv2D (128 filters)

BatchNormalization

ReLU

Conv2D (128 filters)

BatchNormalization

ReLU

MaxPooling

Block 4:

Conv2D (256 filters)

BatchNormalization

ReLU

Conv2D (256 filters)

BatchNormalization

ReLU

MaxPooling

Classifier:

GlobalAveragePooling

Dropout (0.3)

Dense (10, Softmax)

Regularization:

L2 weight regularization

Dropout

ReduceLROnPlateau

EarlyStopping

Experiments Conducted

The following experiments were performed:

Initial 3-block CNN model

Addition of 4th convolution block

Hyperparameter tuning (learning rate adjustments)

Batch normalization integration

Dropout regularization tuning

Comparison with ResNet50 transfer learning

CPU-only training optimization

Final decision:
Custom CNN performed better for this dataset and was finalized.

Final Performance

Test Accuracy: 92%

Class-wise performance shows strong precision and recall across all categories, with highest accuracy in Forest and Residential classes.

Deployment

The trained model was deployed using Streamlit Cloud.

Live Application:
https://cnneurosat-harsha.streamlit.app/

GitHub Repository:
https://github.com/HARSHA-646/Cnn_EuroSat

Technologies Used

Python 3.13

TensorFlow 2.20

Keras (via TensorFlow)

NumPy

Streamlit

Scikit-learn

Live Application:
https://cnneurosat-harsha.streamlit.app/

GitHub Repository:
https://github.com/HARSHA-646/Cnn_EuroSat

Author

Pekala Harsha Vardhan

