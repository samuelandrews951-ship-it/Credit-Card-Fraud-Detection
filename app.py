import streamlit as st
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

# App title
st.title("💳 Credit Card Fraud Detection Analyzer")

st.write("Upload a credit card transaction dataset to detect fraud.")

# File upload
uploaded_file = st.file_uploader("Upload CSV file", type=["csv"])

if uploaded_file is not None:
    # Read dataset
    data = pd.read_csv(uploaded_file)
    st.subheader("📊 Dataset Preview")
    st.write(data.head())

    # Check target column
    if "Class" not in data.columns:
        st.error("Dataset must contain a 'Class' column")
    else:
        # Features & target
        X = data.drop("Class", axis=1)
        y = data["Class"]

        # Train-test split
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )

        # Train model
        model = LogisticRegression(max_iter=1000)
        model.fit(X_train, y_train)

        # Predictions
        y_pred = model.predict(X_test)

        # Results
        st.subheader("✅ Model Performance")
        st.write("Accuracy:", accuracy_score(y_test, y_pred))

        st.subheader("📄 Classification Report")
        st.text(classification_report(y_test, y_pred))

        # User input for prediction
        st.subheader("🔍 Test a New Transaction")

        input_data = {}
        for col in X.columns:
            input_data[col] = st.number_input(f"Enter {col}", value=0.0)

        if st.button("Predict Fraud"):
            input_df = pd.DataFrame([input_data])
            prediction = model.predict(input_df)

            if prediction[0] == 1:
                st.error("🚨 Fraudulent Transaction Detected!")
            else:
                st.success("✅ Transaction is Not Fraudulent")
