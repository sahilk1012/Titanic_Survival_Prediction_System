import streamlit as st
import numpy as np
import joblib
import os

# Define the path to the model
MODEL_PATH = 'titanic_model.pkl'

# Create the UI layout
st.set_page_config(page_title="Titanic Survival Predictor", page_icon="🚢")
st.title("🚢 Titanic Survival Prediction App")
st.write("Enter the passenger's details below to predict whether they would have survived.")

# Check if the model has been trained and saved
if not os.path.exists(MODEL_PATH):
    st.error("Model file not found! Please run `python train_model.py` first to generate 'titanic_model.pkl'.")
else:
    # Load the trained model
    model = joblib.load(MODEL_PATH)

    # Layout using Streamlit columns for a cleaner UI
    col1, col2 = st.columns(2)

    with col1:
        pclass = st.selectbox("Passenger Class (Pclass)", options=[1, 2, 3], help="1 = 1st, 2 = 2nd, 3 = 3rd")
        sex = st.selectbox("Sex", options=["Male", "Female"])
        age = st.number_input("Age", min_value=0.0, max_value=120.0, value=25.0)
        fare = st.number_input("Passenger Fare", min_value=0.0, max_value=600.0, value=15.0)

    with col2:
        sibsp = st.number_input("Siblings/Spouses Aboard (SibSp)", min_value=0, max_value=10, value=0)
        parch = st.number_input("Parents/Children Aboard (Parch)", min_value=0, max_value=10, value=0)
        embarked = st.selectbox("Port of Embarkation", options=["Southampton (S)", "Cherbourg (C)", "Queenstown (Q)"])

    # Mapping categorical inputs to the numerical format the model was trained on
    sex_mapping = {"Male": 0, "Female": 1}
    embarked_mapping = {"Southampton (S)": 0, "Cherbourg (C)": 1, "Queenstown (Q)": 2}

    st.markdown("---")
    
    # Prediction Button
    if st.button("Predict Survival Status", use_container_width=True):
        
        # Prepare the feature array for prediction
        # Order MUST match the training data: ['Pclass', 'Sex', 'Age', 'SibSp', 'Parch', 'Fare', 'Embarked']
        input_features = np.array([[
            pclass,
            sex_mapping[sex],
            age,
            sibsp,
            parch,
            fare,
            embarked_mapping[embarked]
        ]])

        # Run prediction
        prediction = model.predict(input_features)

        # Display results
        st.subheader("Prediction Result:")
        if prediction[0] == 0:
            st.error("💔 THE PERSON WOULD NOT HAVE SURVIVED")
        else:
            st.success("🎉 THE PERSON WOULD HAVE SURVIVED")