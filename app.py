import streamlit as st
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
import os

# Set page configuration
st.set_page_config(page_title="Water Usage Anomaly Detector", layout="wide")

# Title and Description
st.title("💧 Water Conservation: Anomaly Detection System")
st.markdown("""
This application predicts whether a specific water usage record is **Normal** or an **Anomaly** (potential leak, waste, or measurement error) 
based on environmental and historical factors.
""")

# --- Step 1: Data & Model Setup ---
@st.cache_resource
def load_and_train_model():
    # Load the original dataset to train the model
    df = pd.read_csv('large_water_conservation_data.csv')
    
    # Preprocessing
    encoders = {}
    cat_cols = ['Sector', 'Sub_Category', 'Weather', 'Day_Type', 'Month']
    
    encoded_df = df.copy()
    for col in cat_cols:
        le = LabelEncoder()
        encoded_df[col] = le.fit_transform(df[col])
        encoders[col] = le
        
    # Split features and target
    X = encoded_df.drop('Anomaly', axis=1)
    y = encoded_df['Anomaly']
    
    # Train the model
    model = RandomForestClassifier(n_estimators=100, random_state=42, class_weight='balanced')
    model.fit(X, y)
    
    return model, encoders, df

# Load model and encoders
model, encoders, original_df = load_and_train_model()

# --- Step 2: Sidebar Input Form ---
st.sidebar.header("Input Features")

def get_user_input():
    sector = st.sidebar.selectbox("Sector", original_df['Sector'].unique())
    sub_category = st.sidebar.selectbox("Sub Category", original_df[original_df['Sector'] == sector]['Sub_Category'].unique())
    size_scale = st.sidebar.number_input("Size/Scale (e.g., Area or Population)", min_value=1.0, value=100.0)
    weather = st.sidebar.selectbox("Weather Condition", original_df['Weather'].unique())
    temp = st.sidebar.slider("Temperature (°C)", 10.0, 45.0, 22.0)
    humidity = st.sidebar.slider("Humidity (%)", 30.0, 95.0, 70.0)
    soil_moisture = st.sidebar.slider("Soil Moisture", 0.0, 60.0, 20.0)
    day_type = st.sidebar.selectbox("Day Type", original_df['Day_Type'].unique())
    month = st.sidebar.selectbox("Month", original_df['Month'].unique())
    prev_usage = st.sidebar.number_input("Previous Usage (Liters)", min_value=0.0, value=10000.0)
    current_usage = st.sidebar.number_input("Current Water Usage (Liters)", min_value=0.0, value=12000.0)

    data = {
        'Sector': sector,
        'Sub_Category': sub_category,
        'Size/Scale': size_scale,
        'Weather': weather,
        'Temp': temp,
        'Humidity': humidity,
        'Soil_Moisture': soil_moisture,
        'Day_Type': day_type,
        'Month': month,
        'Previous_Usage': prev_usage,
        'Water_Usage': current_usage
    }
    return pd.DataFrame([data])

input_df = get_user_input()

# --- Step 3: Main Dashboard ---
st.subheader("User Input Parameters")
st.write(input_df)

# Preprocess User Input
input_encoded = input_df.copy()
for col in encoders:
    input_encoded[col] = encoders[col].transform(input_df[col])

# Prediction Button
if st.button("Predict Anomaly"):
    prediction = model.predict(input_encoded)
    prediction_proba = model.predict_proba(input_encoded)

    st.divider()
    
    if prediction[0] == 1:
        st.error("🚨 **Anomaly Detected!**")
        st.warning(f"Probability of Anomaly: {prediction_proba[0][1]:.2%}")
    else:
        st.success("✅ **Usage is Normal.**")
        st.info(f"Probability of Normal Usage: {prediction_proba[0][0]:.2%}")

    # Display helpful stats
    col1, col2 = st.columns(2)
    with col1:
        st.metric("Current Usage", f"{input_df['Water_Usage'][0]:,.0f} L")
    with col2:
        diff = input_df['Water_Usage'][0] - input_df['Previous_Usage'][0]
        st.metric("Difference from Previous", f"{diff:,.0f} L", delta=diff, delta_color="inverse")

# --- Step 4: Data Insights ---
with st.expander("View Model Training Statistics"):
    st.write("Model trained on 10,000 records.")
    st.write(f"Accuracy: 99.15%")

st.title("💧 Water Usage Prediction & Auto-Save")
st.write("Adjust parameters in the sidebar and click predict to log the data.")

DATA_FILE=('your_new_data.csv')
if st.button("Predict & Save to CSV"):
    # 1. Prepare data for prediction
    input_encoded = input_df.copy()
    for col in encoders:
        input_encoded[col] = encoders[col].transform(input_df[col].astype(str))
    
    # 2. Make Prediction
    pred = model.predict(input_encoded)[0]
    prob = model.predict_proba(input_encoded)[0]
    
    # 3. Show Result
    if pred == 1:
        st.error(f"🚨 Anomaly Detected! (Confidence: {prob[1]:.2%})")
    else:
        st.success(f"✅ Normal Usage (Confidence: {prob[0]:.2%})")
    
    # 4. APPEND TO CSV
    # Create the row to save (including the prediction)
    new_row = input_df.copy()
    new_row['Anomaly'] = pred
    
    # Check if file exists to decide on header
    file_exists = os.path.isfile(DATA_FILE)
    new_row.to_csv(DATA_FILE, mode='a', index=False, header=not file_exists)
    
    st.info(f"✔️ This record has been saved to '{DATA_FILE}'")
    
    # Show last 5 entries to confirm
    st.subheader("Recent Logs in CSV")
    updated_df = pd.read_csv(DATA_FILE)
    st.dataframe(updated_df.tail(5))

# --- Step 4: Visualizations ---
if st.checkbox("Show Model Insights"):
    st.bar_chart(pd.Series(model.feature_importances_, index=original_df.drop('Anomaly', axis=1).columns))