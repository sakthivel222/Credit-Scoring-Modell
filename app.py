
import streamlit as st
import pandas as pd
import joblib

# Page configuration
st.set_page_config(
    page_title="Credit Scoring System",
    layout="wide"
)

# Load dataset and trained model
df = pd.read_csv("dataset/credit_data.csv")
model = joblib.load("models/credit_scoring_model.pkl")

# Get all 20 input features
X = df.drop("class", axis=1)

st.title("Credit Scoring Prediction System")
st.write("Predict customer creditworthiness using Machine Learning.")

st.header("Customer Financial Details")

# Store customer inputs
input_values = {}

# Create form
with st.form("credit_form"):

    st.subheader("Enter Customer Information")

    for column in X.columns:

        if pd.api.types.is_numeric_dtype(X[column]):

            default_value = float(X[column].median())

            input_values[column] = st.number_input(
                column.replace("_", " ").title(),
                value=default_value
            )

        else:

            options = X[column].dropna().unique().tolist()

            input_values[column] = st.selectbox(
                column.replace("_", " ").title(),
                options
            )

    submitted = st.form_submit_button(
        "Predict Creditworthiness"
    )

# Prediction
if submitted:

    input_df = pd.DataFrame(
        [input_values],
        columns=X.columns
    )

    prediction = model.predict(input_df)

    st.subheader("Prediction Result")

    if prediction[0] == "good":

        st.success("Predicted Credit Category: GOOD")

    else:

        st.error("Predicted Credit Category: BAD")

    st.write("Customer Input Details:")
    st.dataframe(input_df)
