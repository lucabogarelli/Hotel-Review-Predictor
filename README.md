# Hotel Review Score Prediction with Multi-Input Deep Learning

## Overview
This project builds a multi-input deep learning model to predict a hotel's **Review Score** (a continuous rating from 0 to 10). The model utilizes a combination of **text reviews** and structured **metadata** to make its predictions, treating the problem as a regression task.

## Data Preprocessing
The dataset is split into 70% training, 15% validation, and 15% test sets. 

**Structured Features (Metadata):**
* Unused columns (e.g., `Hotel_Address`, `Reviewer_Nationality`, `Review_Type`, `Average_Score`) are dropped.
* Categorical features (`Hotel_Name`) are label-encoded, and `Review_Date` is converted into a numeric `YYYYMMDD` format.
* Features are scaled using `MinMaxScaler` to fall within the [0, 1] range.

**Text Features (Reviews):**
* Text is cleaned by replacing hyphens with spaces, removing punctuation, and filtering out non-alphabetic words.
* Words are converted to lowercase and tokenized into integer IDs based on a vocabulary built from the training set.
* Sequences are padded to a fixed length of 400 tokens (the length of the longest review).

## Model Architecture
The model uses a multi-branch architecture built with Keras:
1. **Metadata Branch:** A Feed-Forward Neural Network (FFNN) consisting of Dense layers with ReLU activation and Dropout for regularization.
2. **Text Branch:** An Embedding layer followed by Long-Short Term Memory (LSTM) layers with `tanh` activation, `sigmoid` recurrent activation, and Dropout.
3. **Merge & Output:** The outputs of both branches are concatenated. The final layer is a Dense unit with a sigmoid activation, followed by a `Lambda` layer that scales the output to the [0, 10] range to match the review scores.

## Training and Evaluation
* **Loss Function:** Mean Squared Error (MSE).
* **Optimizer:** Adam.
* **Hyperparameter Tuning:** A 3-fold Cross-Validation is performed over a randomly sampled subset of configurations (tuning Dense units, LSTM units, Dropout rate, and Learning rate).
* **Results:** The best configuration achieves a Mean Squared Error (MSE) of approximately **4.255** on the unseen test set.
