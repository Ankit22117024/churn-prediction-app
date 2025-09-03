# Import necessary libraries
import streamlit as st
import pandas as pd
import pickle

# --- Load the Saved Artifacts ---

# Using st.cache_resource to load the model and other objects only once for efficiency
@st.cache_resource
def load_artifacts():
    """
    This function loads the saved model, scaler, and training columns from disk.
    The @st.cache_resource decorator ensures this function is only run once.
    """
    with open('model.pkl', 'rb') as file:
        model = pickle.load(file)
    with open('scaler.pkl', 'rb') as file:
        scaler = pickle.load(file)
    with open('training_columns.pkl', 'rb') as file:
        training_columns = pickle.load(file)
    return model, scaler, training_columns

# Load the artifacts at the start of the app
model, scaler, training_columns = load_artifacts()


# --- The App's User Interface ---

st.title("Customer Churn Prediction App")
st.markdown("Enter the customer's details below to predict whether they will churn or not.")

# Create columns for a cleaner layout
col1, col2 = st.columns(2)

# Input fields in the first column
with col1:
    st.header("Account Information")
    tenure = st.number_input("Tenure (months)", min_value=0, max_value=72, value=12)
    contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
    paperless_billing = st.radio("Paperless Billing", ["Yes", "No"])
    payment_method = st.selectbox("Payment Method", ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"])
    monthly_charges = st.number_input("Monthly Charges ($)", min_value=0.0, max_value=120.0, value=75.5)
    total_charges = st.number_input("Total Charges ($)", min_value=0.0, value=monthly_charges * tenure, disabled=True)

# Input fields in the second column
with col2:
    st.header("Customer Details & Services")
    gender = st.selectbox("Gender", ["Male", "Female"])
    senior_citizen = st.radio("Senior Citizen", ["No", "Yes"])
    partner = st.radio("Partner", ["No", "Yes"])
    dependents = st.radio("Dependents", ["No", "Yes"])
    internet_service = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
    tech_support = st.selectbox("Tech Support", ["Yes", "No", "No internet service"])


# --- Prediction Logic ---

# A button to trigger the prediction
if st.button("Predict Churn", type="primary"):

    # 1. Collect all inputs into a dictionary
    customer_data = {
        'gender': gender,
        'SeniorCitizen': 1 if senior_citizen == 'Yes' else 0,
        'Partner': partner,
        'Dependents': dependents,
        'tenure': tenure,
        'PhoneService': 'Yes', # Assuming Yes, can be made an input if needed
        'MultipleLines': 'No', # Assuming No, can be made an input if needed
        'InternetService': internet_service,
        'OnlineSecurity': 'No', # Assuming No, can be made an input if needed
        'OnlineBackup': 'No', # Assuming No, can be made an input if needed
        'DeviceProtection': 'No', # Assuming No, can be made an input if needed
        'TechSupport': tech_support,
        'StreamingTV': 'No', # Assuming No, can be made an input if needed
        'StreamingMovies': 'No', # Assuming No, can be made an input if needed
        'Contract': contract,
        'PaperlessBilling': paperless_billing,
        'PaymentMethod': payment_method,
        'MonthlyCharges': monthly_charges,
        'TotalCharges': total_charges
    }

    # 2. Convert to DataFrame and preprocess it exactly as the training data
    df = pd.DataFrame([customer_data])
    df_processed = pd.get_dummies(df)
    df_processed = df_processed.reindex(columns=training_columns, fill_value=0)
    df_scaled = scaler.transform(df_processed)

    # 3. Make the prediction
    prediction = model.predict(df_scaled)[0]
    probability = model.predict_proba(df_scaled)[0][1]
    churn_probability_percentage = probability * 100

    # 4. Display the result
    st.subheader("Prediction Result")
    if prediction == 1:
        st.error(f"🚨 This customer is LIKELY TO CHURN with a probability of {churn_probability_percentage:.2f}%.")
    else:
        st.success(f"✅ This customer is UNLIKELY TO CHURN. Churn probability is {churn_probability_percentage:.2f}%.")