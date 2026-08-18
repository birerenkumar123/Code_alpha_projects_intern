import streamlit as st
import pickle
import numpy as np

# 1. Load the saved model and scaler
with open('loan_model.pkl', 'rb') as model_file:
    model = pickle.load(model_file)

with open('scaler.pkl', 'rb') as scaler_file:
    scaler = pickle.load(scaler_file)

# 2. UI Title & Inputs
st.title("Loan Eligibility Prediction App")

gender = st.selectbox("Gender", ["Female", "Male"])
married = st.selectbox("Married", ["No", "Yes"])
dependents = st.number_input("Number of Dependents", min_value=0, max_value=5, value=0)
education = st.selectbox("Education", ["Graduate", "Not Graduate"])
self_employed = st.selectbox("Self Employed", ["No", "Yes"])
applicant_income = st.number_input("Applicant Income", min_value=0, value=3000)
coapplicant_income = st.number_input("Coapplicant Income", min_value=0, value=1000)
loan_amount = st.number_input("Loan Amount", min_value=0, value=100)
loan_term = st.number_input("Loan Amount Term (in days)", min_value=0, value=360)
credit_history = st.selectbox("Credit History (1: Good, 0: Poor)", [1, 0])
property_area = st.selectbox("Property Area", ["Semiurban", "Urban", "Rural"])

# 3. Process inputs when user clicks Predict
if st.button("Check Loan Eligibility"):
    # Encode inputs according to your notebook's mapping logic
    gender_enc = 1 if gender == "Male" else 0
    married_enc = 1 if married == "Yes" else 0
    edu_enc = 0 if education == "Graduate" else 1
    emp_enc = 1 if self_employed == "Yes" else 0
    
    # Property area mapping: Semiurban -> 0, Urban -> 1, Rural -> 2
    area_map = {"Semiurban": 0, "Urban": 1, "Rural": 2}
    area_enc = area_map[property_area]

    # Combine into input array (must match feature order from xtrain)
    raw_inputs = np.array([[
        gender_enc, married_enc, dependents, edu_enc, emp_enc,
        applicant_income, coapplicant_income, loan_amount, 
        loan_term, credit_history, area_enc
    ]])

    # Scale the inputs using loaded scaler
    scaled_inputs = scaler.transform(raw_inputs)

    # Predict using loaded model
    prediction = model.predict(scaled_inputs)

    # Display results
    if prediction[0] == 1:
        st.success("Loan Approved! (Y)")
    else:
        st.error("Loan Rejected! (N)")