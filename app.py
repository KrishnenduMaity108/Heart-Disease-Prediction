import streamlit as st
import pandas as pd
import pickle
import base64
from collections import Counter
import json
from streamlit_oauth import OAuth2Component

# --- GOOGLE OAUTH CONFIGURATION ---
# Replace these with your actual keys from Google Cloud Console
CLIENT_ID = ""
CLIENT_SECRET = ""
AUTHORIZE_URL = "https://accounts.google.com/o/oauth2/v2/auth"
TOKEN_URL = "https://oauth2.googleapis.com/token"
REFRESH_TOKEN_URL = "https://oauth2.googleapis.com/token"
REVOKE_TOKEN_URL = "https://oauth2.googleapis.com/revoke"

# --- INITIALIZE SESSION STATE ---
if "authenticated" not in st.session_state:
    st.session_state.authenticated = False
if "user_email" not in st.session_state:
    st.session_state.user_email = ""

# --- AUTHENTICATION INTERFACE ---
if not st.session_state.authenticated:
    st.title("🔐 Project Login Portal")
    st.write("Please sign in to access the Heart Disease Predictor.")
    
    # Google OAuth Button
    oauth2 = OAuth2Component(CLIENT_ID, CLIENT_SECRET, AUTHORIZE_URL, TOKEN_URL, REFRESH_TOKEN_URL, REVOKE_TOKEN_URL)
    
    # Note: redirect_uri must match exactly what you put in Google Cloud Console
    result = oauth2.authorize_button(
        name="Continue with Google",
        icon="https://www.google.com/favicon.ico",
        redirect_uri="http://localhost:8501", 
        scope="openid email profile",
        key="google",
        use_container_width=True
    )
    
    if result:
        # Decode the Google token to extract the user's email
        id_token = result["token"]["id_token"]
        payload = id_token.split(".")[1]
        payload += "=" * ((4 - len(payload) % 4) % 4) # Fix padding
        user_info = json.loads(base64.b64decode(payload))
        
        st.session_state.authenticated = True
        st.session_state.user_email = user_info.get("email", "Google User")
        st.rerun()

# --- PROTECTED APP CONTENT ---
else:
    # Sidebar Logout Button
    with st.sidebar:
        st.write(f"Logged in as: **{st.session_state.user_email}**")
        if st.button("Log Out"):
            st.session_state.authenticated = False
            st.session_state.user_email = ""
            st.rerun()

    def get_binary_file_downloader_html(df):
        csv = df.to_csv(index=False)
        b64 = base64.b64encode(csv.encode()).decode()
        href = f'<a href="data:file/csv;base64,{b64}" download="predictions.csv">Download Predictions CSV</a>'
        return href

    def validate_tab1_inputs(age, resting_bp, cholesterol, max_hr, oldpeak):
        errors = []
        if age < 1 or age > 120:
            errors.append("Age must be between 1 and 120 years.")
        if resting_bp <= 0:
            errors.append("Resting Blood Pressure must be greater than 0 mm Hg.")
        elif resting_bp < 50 or resting_bp > 250:
            errors.append("Resting Blood Pressure must be between 50 and 250 mm Hg.")
        if cholesterol <= 0:
            errors.append("Serum Cholesterol cannot be 0 — enter a valid value in mg/dl.")
        elif cholesterol < 100 or cholesterol > 600:
            errors.append("Serum Cholesterol must be between 100 and 600 mg/dl.")
        if max_hr < 60:
            errors.append("Maximum Heart Rate must be at least 60 bpm.")
        elif max_hr > 202:
            errors.append("Maximum Heart Rate must not exceed 202 bpm.")
        if oldpeak < 0:
            errors.append("Oldpeak (ST Depression) cannot be negative.")
        elif oldpeak > 10:
            errors.append("Oldpeak (ST Depression) must not exceed 10.0.")
        return errors

    MODEL_NAMES = ['tree.pkl', 'LogisticR.pkl', 'RandomForest.pkl', 'SVM.pkl']

    def ensemble_predict(data):
        predictions = []
        rf_prediction = None
        for model_name in MODEL_NAMES:
            model = pickle.load(open(model_name, 'rb'))
            prediction = int(model.predict(data)[0])
            predictions.append(prediction)
            if model_name == 'RandomForest.pkl':
                rf_prediction = prediction
        vote_counts = Counter(predictions)
        if vote_counts[0] == vote_counts[1] == 2:
            return rf_prediction
        return vote_counts.most_common(1)[0][0]

    st.title("Heart Disease Predictor")
    tab1, tab2 = st.tabs(['Predict', 'Bulk Predict'])
    
    with tab1:
        col1, col2 = st.columns(2)
        with col1:
            age = st.number_input("Age (years)", min_value=0, max_value=150)
            sex = st.selectbox("Sex", ["Male", "Female"])
            chest_pain = st.selectbox(
                "Chest Pain Type",
                ["Typical Angina", "Atypical Angina", "Non-Anginal Pain", "Asymptomatic"]
            )
            resting_bp = st.number_input("Resting Blood Pressure (mm Hg)", min_value=0, max_value=300)
            cholesterol = st.number_input("Serum Cholesterol (mg/dl)", min_value=0)
            fasting_bs = st.selectbox("Fasting Blood Sugar", ["< 120 mg/dl", ">= 120 mg/dl"])

        with col2:
            resting_ecg = st.selectbox(
                "Resting ECG Results",
                ["Normal", "ST-T wave Abnormality", "Left Ventricular Hypertrophy"]
            )
            max_hr = st.number_input("Maximum Heart Rate Achieved (bpm)", value=60, step=1)
            exercise_angina = st.selectbox("Exercise-Induced Angina", ["Yes", "No"])
            oldpeak = st.number_input("Oldpeak (ST Depression)", value=0.0, step=0.1, format="%.1f")
            st_slope = st.selectbox("Slope of Peak Exercise ST Segment", ["Upsloping", "Flat", "Downsloping"])

        if st.button("Submit"):
            validation_errors = validate_tab1_inputs(age, resting_bp, cholesterol, max_hr, oldpeak)
            if validation_errors:
                for message in validation_errors:
                    st.error(message)
            else:
                sex_encoded = 0 if sex == "Male" else 1
                chest_pain_encoded = ["Atypical Angina", "Non-Anginal Pain", "Asymptomatic", "Typical Angina"].index(chest_pain)
                fasting_bs_encoded = 1 if fasting_bs == "> 120 mg/dl" else 0
                resting_ecg_encoded = ["Normal", "ST-T wave Abnormality", "Left Ventricular Hypertrophy"].index(resting_ecg)
                exercise_angina_encoded = 1 if exercise_angina == "Yes" else 0
                st_slope_encoded = ["Upsloping", "Flat", "Downsloping"].index(st_slope)

                input_data = pd.DataFrame({
                    'Age': [age], 'Sex': [sex_encoded], 'ChestPainType': [chest_pain_encoded],
                    'RestingBP': [resting_bp], 'Cholesterol': [cholesterol], 'FastingBS': [fasting_bs_encoded],
                    'RestingECG': [resting_ecg_encoded], 'MaxHR': [max_hr], 'ExerciseAngina': [exercise_angina_encoded],
                    'Oldpeak': [oldpeak], 'ST_Slope': [st_slope_encoded]
                })

                final_prediction = ensemble_predict(input_data)
                if final_prediction == 0:
                    st.success("No Heart Disease Detected")
                else:
                    st.error("Heart Disease Detected")

    with tab2:
        st.title("Upload CSV file")
        st.subheader('Instructions to note before uploading the files')
        st.info("""
            1. no NaN values allowed.
            2. Total 11 features in this order ('Age', 'Sex', 'ChestPainType','RestingBP', 'Cholesterol', 'FastingBS', 
            'RestingECG', 'MaxHR','ExerciseAngina', 'Oldpeak', 'ST_Slope').\n
            3.  Check the spellings of the feature names.
            4. Feature values conventions: \n
                - Age: age of the patient [years] \n
                - Sex: sex of the patient [0: Male, 1: Female] \n
                - ChestPainType: chest pain type [3: Typical Angina, 0: Atypical Angina, 1: Non-Anginal Pain, 2: Asymptomatic] \n
                - RestingBP: resting blood pressure [mm Hg] \n
                - Cholesterol: serum cholesterol [mg/dl] \n
                - FastingBS: fasting blood sugar [1: if FastingBS > 120 mg/dl, 0: otherwise] \n
                - RestingECG: resting electrocardiogram results [0: Normal, 1: having ST-T wave abnormality (T wave inversions and/or ST elevation or depression of > 0.05 mV), 2: probable or definite left ventricular hypertrophy] \n
                - MaxHR: maximum heart rate achieved [Numeric value between 60 and 202] \n
                - ExerciseAngina: exercise-induced angina [1: Yes, 0: No] \n
                - Oldpeak: oldpeak = ST [Numeric value measured in depression] \n
                - ST_Slope: the slope of the peak exercise ST segment [0: upsloping, 1: flat, 2: downsloping] \n 
                """)
        
        uploaded_file = st.file_uploader("Upload a CSV file", type=["csv"])

        if uploaded_file is not None:
            input_data = pd.read_csv(uploaded_file)
            model = pickle.load(open('RandomForest.pkl', 'rb'))

            expected_columns = ['Age', 'Sex', 'ChestPainType', 'RestingBP', 'Cholesterol', 'FastingBS', 'RestingECG', 'MaxHR', 'ExerciseAngina', 'Oldpeak', 'ST_Slope']
            
            if set(expected_columns).issubset(input_data.columns):
                input_data['Prediction RF'] = None
                for i in range(len(input_data)):
                    arr = input_data.iloc[i, :-1].values
                    input_data.loc[i, 'Prediction RF'] = model.predict([arr])[0]
                
                input_data.to_csv('PredictedHeartRF.csv')
            
                st.subheader("Predictions:")
                st.write(input_data) 
                st.markdown(get_binary_file_downloader_html(input_data), unsafe_allow_html=True)
            else:
                st.warning("please make sure the uploaded csv file has the correct columns")
        else:
            st.info("Please upload a CSV file to see the predictions.")
