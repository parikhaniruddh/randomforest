import streamlit as st
import joblib
import pandas as pd

# Load the trained model and feature names
model = joblib.load('random_forest_model.pkl')
feature_names = joblib.load('feature_names.pkl')

st.title('Order Conversion Prediction')

st.write('Enter the features to predict order conversion:')

# Create input fields for each feature
input_data = {}
for feature in feature_names:
    input_data[feature] = st.number_input(feature, value=0.0)

# Create a DataFrame from the input data
input_df = pd.DataFrame([input_data])

# Make prediction
if st.button('Predict'):
    prediction = model.predict(input_df)
    if prediction[0] == 1:
        st.success('Prediction: Order will be converted')
    else:
        st.error('Prediction: Order will not be converted')
