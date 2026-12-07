## MiniPlaces scene classification

COSC 50523 Deep Learning Semester project
Texas Christian University
Axis Raiders: Giang Tran, An Cao, and Anneliise Larson

## Project Overview 
The goal of this project is to classify the MiniPlaces dataset into the 100 scene categories. We compare three model architectures: logistic regression (baseline), multilayer perceptron (MLP), and convolutional neural network (CNN).

The central question we are investigating is whether a CNN's built-in assumption that nearby pixels are related beats models that treat an image as a flat vector. 

## Dataset and Preprocessing
We use MiniPlaces, a subset of the Places2 dataset, available at:
https://github.com/CSAILVision/miniplaces

The MiniPlaces subset contains 100 scene categories and 120,000 images sized 128x128. This MiniPlaces subset contains 100,000 training images, 10,000 validation, and 10,000 for testing. 

However, the official test labels are not publicly available. Therefore, we use the official validation set as our held-out test set and create a stratified validation split from the original training set.

- Training: 90,000 images (90% of official training data)
- Validation: 10,000 images (10% of official training data)
- Testing: 10,000 images (official validation set)

Images are converted to RGB, resized to 128 × 128, and normalized using ImageNet mean and standard deviation. Random horizontal flipping is applied during training only.

## Setup

## Logisitic Regression

## Run

## MLP

## CNN

## Files