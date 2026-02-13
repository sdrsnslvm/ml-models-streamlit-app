import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    matthews_corrcoef,
    confusion_matrix
)

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier


# -----------------------------
# Page Title
# -----------------------------
st.title("Adult Income Classification App")
st.write("Predict whether income >50K or <=50K")

# -----------------------------
# Load Dataset (Training Data)
# -----------------------------
@st.cache_data
def load_data():
    df = pd.read_csv("adult.csv")
    return df

df = load_data()

st.subheader("Dataset Preview")
st.dataframe(df.head())

# -----------------------------
# Preprocessing
# -----------------------------
df = df.replace(" ?", np.nan)
df = df.dropna()

label_encoders = {}

for column in df.columns:
    if df[column].dtype == object:
        le = LabelEncoder()
        df[column] = le.fit_transform(df[column])
        label_encoders[column] = le

X = df.drop("income", axis=1)
y = df["income"]

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)

# -----------------------------
# Model Selection
# -----------------------------
model_choice = st.selectbox(
    "Select Model",
    [
        "Logistic Regression",
        "Decision Tree",
        "KNN",
        "Naive Bayes",
        "Random Forest",
        "XGBoost"
    ]
)

# -----------------------------
# Initialize Models
# -----------------------------
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Decision Tree": DecisionTreeClassifier(),
    "KNN": KNeighborsClassifier(),
    "Naive Bayes": GaussianNB(),
    "Random Forest": RandomForestClassifier(),
    "XGBoost": XGBClassifier(eval_metric="logloss")
}

model = models[model_choice]

# -----------------------------
# Train Model
# -----------------------------
model.fit(X_train, y_train)

# -----------------------------
# Predictions
# -----------------------------
y_pred = model.predict(X_test)

# AUC needs probability
if hasattr(model, "predict_proba"):
    y_prob = model.predict_proba(X_test)[:, 1]
    auc = roc_auc_score(y_test, y_prob)
else:
    auc = "Not Available"

# -----------------------------
# Metrics
# -----------------------------
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)
mcc = matthews_corrcoef(y_test, y_pred)

# -----------------------------
# Display Metrics
# -----------------------------
st.subheader("Model Evaluation Metrics")

st.write("Accuracy:", round(accuracy, 4))
st.write("Precision:", round(precision, 4))
st.write("Recall:", round(recall, 4))
st.write("F1 Score:", round(f1, 4))
st.write("MCC:", round(mcc, 4))

if auc != "Not Available":
    st.write("AUC Score:", round(auc, 4))
else:
    st.write("AUC Score:", auc)

# -----------------------------
# Confusion Matrix
# -----------------------------
st.subheader("Confusion Matrix")

cm = confusion_matrix(y_test, y_pred)

fig, ax = plt.subplots()
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax)
plt.xlabel("Predicted")
plt.ylabel("Actual")

st.pyplot(fig)

# -----------------------------
# CSV Upload for Testing
# -----------------------------
st.subheader("Upload Test Dataset (Optional)")

uploaded_file = st.file_uploader("Upload CSV file", type=["csv"])

if uploaded_file is not None:
    test_df = pd.read_csv(uploaded_file)

    st.write("Uploaded Data Preview")
    st.dataframe(test_df.head())

    # Encode uploaded data
    for column in test_df.columns:
        if column in label_encoders:
            test_df[column] = label_encoders[column].transform(test_df[column])

    test_scaled = scaler.transform(test_df)

    predictions = model.predict(test_scaled)

# Convert 0/1 back to income labels
    income_le = label_encoders["income"]
    predicted_labels = income_le.inverse_transform(predictions)

    st.write("Predictions:")
    st.write(predicted_labels)




