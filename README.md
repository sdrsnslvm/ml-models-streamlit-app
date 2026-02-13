a. Problem Statement

This project implements multiple machine learning classification models on the Adult Income dataset and deploys them using a Streamlit web application. The goal is to evaluate and compare model performance using standard classification metrics and provide an interactive interface for predictions.

b. Dataset Description

✔The dataset used is the Adult Income Dataset.
Problem Type: Binary Classification
Objective: Predict whether income exceeds 50K per year
✔Minimum Instances: > 500
✔Minimum Features: > 12

Target Variable:
✔<=50K
✔>50K

Features include demographic and employment attributes such as:
✔age
✔workclass
✔education
✔occupation
✔marital.status
✔relationship
✔race
✔sex
✔hours.per.week
✔capital.gain
✔capital.loss
✔native.country


c. Data Preprocessing

The following preprocessing steps were applied:

✔Replaced missing values (?) with NaN
✔Removed rows with missing data
✔Removed duplicate rows
✔One-hot encoded categorical features
✔Standardized numerical features using StandardScaler

d. Models Implemented

Six classification models were trained and evaluated:

✔Logistic Regression
✔Decision Tree Classifier
✔K-Nearest Neighbors (KNN)
✔Gaussian Naive Bayes
✔Random Forest (Ensemble)
✔XGBoost (Ensemble)

Evaluation Metrics

Each model was evaluated using:
✔Accuracy
✔AUC Score
✔Precision
✔Recall
✔F1 Score
✔Matthews Correlation Coefficient (MCC)


Model Performance Comparison:

                     Accuracy     AUC  Precision  Recall      F1     MCC
Logistic Regression    0.8263  0.8575     0.7345  0.4737  0.5759  0.4911
Decision Tree          0.8106  0.7516     0.6162  0.6342  0.6251  0.4985
KNN                    0.8238  0.8503     0.6603  0.6023  0.6300  0.5156
Naive Bayes            0.7989  0.8563     0.6914  0.3478  0.4628  0.3871
Random Forest          0.8590  0.9112     0.7483  0.6536  0.6977  0.6087
XGBoost                0.8701  0.9274     0.7716  0.6795  0.7226  0.6405


Observations

✔ Logistic Regression
Provides a strong baseline with good accuracy and AUC. However, recall is relatively low, indicating difficulty in identifying positive income cases.

✔ Decision Tree
Shows balanced precision and recall, demonstrating its ability to capture non-linear relationships. Slightly lower AUC suggests weaker probability ranking.

✔ K-Nearest Neighbors (KNN)
Delivers stable performance with improved recall compared to Logistic Regression. Sensitive to feature scaling but performs consistently.

✔ Naive Bayes
Achieves good AUC but low recall, reflecting limitations of the conditional independence assumption for this dataset.

✔ Random Forest (Ensemble)
Significantly improves overall performance across all metrics. Higher MCC indicates better class balance handling and generalization.

✔ XGBoost (Ensemble)
Produces the best results among all models. Highest Accuracy, AUC, F1, and MCC confirm superior predictive capability due to boosting.   in table format like column names ML Model Name Observation about model performance

Streamlit App Features

The deployed Streamlit application includes:
✔ CSV dataset upload
✔ Model selection dropdown
✔ Display of evaluation metrics
✔ Confusion matrix visualization

