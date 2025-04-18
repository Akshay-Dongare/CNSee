import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import paho.mqtt.client as mqtt
import json
import queue
import threading
from datetime import datetime, timedelta
import time
import numpy as np
import joblib
import pickle
import os

# Config
MQTT_BROKER = "localhost"
MQTT_PORT = 1883
MQTT_TOPIC = "machine/data"
VOLTAGE = 220
WINDOW_SIZE = 60  # 60 minutes
SLIDE_STEP = 5    # 5 minutes
N_FUTURE_STEPS = 10  # Future steps for vibration forecasting

# Temperature thresholds for color changes
TEMP_THRESHOLDS = {
    "normal": 60,  # Below this is normal (green)
    "warning": 80, # Below this is warning (yellow)
    # Above warning is danger (red)
}

# Load the trained models
@st.cache_resource
def load_models():
    models = {}
    model_path = 'models'
    
    # Check if model directory exists
    if not os.path.exists(model_path):
        print(f"Error: Model directory '{model_path}' not found!")
        return {'failure': None, 
                'vibration_forecast': None, 'vib_scaler_x': None, 'vib_scaler_y': None,
                'power_forecast': None, 'power_scaler_x': None, 'power_scaler_y': None,
                'pressure_forecast': None, 'pressure_scaler_x': None, 'pressure_scaler_y': None}
    
    # Define model paths
    failure_model_path = os.path.join(model_path, 'random_forest_model.joblib')
    
    # Vibration model paths
    vibration_model_path = os.path.join(model_path, 'vibration_forecasting_multi_output_xgboost_10steps.joblib')
    x_scaler_path = os.path.join(model_path, 'vibration_scaler_multi_output_xgboost_x.pkl')
    y_scaler_path = os.path.join(model_path, 'vibration_scaler_multi_output_xgboost_y.pkl')
    
    # Power consumption model paths
    power_model_path = os.path.join(model_path, 'power_forecasting_multi_output_xgboost_10steps.joblib')
    power_x_scaler_path = os.path.join(model_path, 'power_scaler_multi_output_xgboost_x.pkl')
    power_y_scaler_path = os.path.join(model_path, 'power_scaler_multi_output_xgboost_y.pkl')
    
    # Pressure model paths
    pressure_model_path = os.path.join(model_path, 'pressure_forecasting_multi_output_xgboost_10steps.joblib')
    pressure_x_scaler_path = os.path.join(model_path, 'pressure_scaler_multi_output_xgboost_x.pkl')
    pressure_y_scaler_path = os.path.join(model_path, 'pressure_scaler_multi_output_xgboost_y.pkl')
    
    # Check which files exist
    print(f"Checking for models in {model_path}:")
    all_paths = [
        failure_model_path, 
        vibration_model_path, x_scaler_path, y_scaler_path,
        power_model_path, power_x_scaler_path, power_y_scaler_path,
        pressure_model_path, pressure_x_scaler_path, pressure_y_scaler_path
    ]
    
    for path in all_paths:
        print(f"  - {path}: {'Found' if os.path.exists(path) else 'Not found'}")
    
    try:
        # Load failure prediction model
        if os.path.exists(failure_model_path):
            models['failure'] = joblib.load(failure_model_path)
            print("Failure prediction model loaded successfully!")
        else:
            print(f"Warning: Failure prediction model not found at '{failure_model_path}'")
            models['failure'] = None
        
        # Load vibration forecasting model and scalers
        if os.path.exists(vibration_model_path):
            models['vibration_forecast'] = joblib.load(vibration_model_path)
            print("Vibration forecasting model loaded successfully!")
        else:
            print(f"Warning: Vibration forecasting model not found at '{vibration_model_path}'")
            models['vibration_forecast'] = None
        
        if os.path.exists(x_scaler_path):
            with open(x_scaler_path, 'rb') as file:
                models['vib_scaler_x'] = pickle.load(file)
            print("Vibration X scaler loaded successfully!")
        else:
            print(f"Warning: Vibration X scaler not found at '{x_scaler_path}'")
            models['vib_scaler_x'] = None
            
        if os.path.exists(y_scaler_path):
            with open(y_scaler_path, 'rb') as file:
                models['vib_scaler_y'] = pickle.load(file)
            print("Vibration Y scaler loaded successfully!")
        else:
            print(f"Warning: Vibration Y scaler not found at '{y_scaler_path}'")
            models['vib_scaler_y'] = None
            
        # Load power consumption forecasting model and scalers
        if os.path.exists(power_model_path):
            models['power_forecast'] = joblib.load(power_model_path)
            print("Power forecasting model loaded successfully!")
        else:
            print(f"Warning: Power forecasting model not found at '{power_model_path}'")
            models['power_forecast'] = None
        
        if os.path.exists(power_x_scaler_path):
            with open(power_x_scaler_path, 'rb') as file:
                models['power_scaler_x'] = pickle.load(file)
            print("Power X scaler loaded successfully!")
        else:
            print(f"Warning: Power X scaler not found at '{power_x_scaler_path}'")
            models['power_scaler_x'] = None
            
        if os.path.exists(power_y_scaler_path):
            with open(power_y_scaler_path, 'rb') as file:
                models['power_scaler_y'] = pickle.load(file)
            print("Power Y scaler loaded successfully!")
        else:
            print(f"Warning: Power Y scaler not found at '{power_y_scaler_path}'")
            models['power_scaler_y'] = None
            
        # Load pressure forecasting model and scalers
        if os.path.exists(pressure_model_path):
            models['pressure_forecast'] = joblib.load(pressure_model_path)
            print("Pressure forecasting model loaded successfully!")
        else:
            print(f"Warning: Pressure forecasting model not found at '{pressure_model_path}'")
            models['pressure_forecast'] = None
        
        if os.path.exists(pressure_x_scaler_path):
            with open(pressure_x_scaler_path, 'rb') as file:
                models['pressure_scaler_x'] = pickle.load(file)
            print("Pressure X scaler loaded successfully!")
        else:
            print(f"Warning: Pressure X scaler not found at '{pressure_x_scaler_path}'")
            models['pressure_scaler_x'] = None
            
        if os.path.exists(pressure_y_scaler_path):
            with open(pressure_y_scaler_path, 'rb') as file:
                models['pressure_scaler_y'] = pickle.load(file)
            print("Pressure Y scaler loaded successfully!")
        else:
            print(f"Warning: Pressure Y scaler not found at '{pressure_y_scaler_path}'")
            models['pressure_scaler_y'] = None
        
        return models
    except Exception as e:
        print(f"Error loading models: {e}")
        import traceback
        traceback.print_exc()
        return {'failure': None, 
                'vibration_forecast': None, 'vib_scaler_x': None, 'vib_scaler_y': None,
                'power_forecast': None, 'power_scaler_x': None, 'power_scaler_y': None,
                'pressure_forecast': None, 'pressure_scaler_x': None, 'pressure_scaler_y': None}

# Page config
st.set_page_config(
    page_title="CNC Milling Machine Monitoring Dashboard",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# Custom CSS
st.markdown("""
    <style>
        .main {
            padding: 0rem 1rem;
        }
        .element-container {
            margin-bottom: 0.5rem;
        }
        [data-testid="stMetricValue"] {
            font-size: 2rem;
        }
        div[data-testid="stHorizontalBlock"] > div {
            width: 50% !important;
            flex: 1 1 calc(50% - 1rem) !important;
            min-width: calc(50% - 1rem) !important;
        }
        .stMarkdown {
            margin-bottom: 0rem;
        }
        [data-testid="stMetricLabel"] {
            display: flex;
            align-items: center;
            gap: 0.5rem;
        }
        .failure-warning {
            padding: 1rem;
            border-radius: 0.5rem;
            margin: 1rem 0;
            animation: pulse 2s infinite;
        }
        @keyframes pulse {
            0% { background-color: rgba(255, 0, 0, 0.1); }
            50% { background-color: rgba(255, 0, 0, 0.3); }
            100% { background-color: rgba(255, 0, 0, 0.1); }
        }
    </style>
""", unsafe_allow_html=True)

# MQTT Setup
data_queue = queue.Queue()

def on_connect(client, userdata, flags, rc, properties=None):
    client.subscribe(MQTT_TOPIC)
    print(f"Connected with result code {rc}")

def on_message(client, userdata, msg):
    try:
        data = json.loads(msg.payload.decode())
        data_queue.put(data)
        print(f"Received data: {data}")
    except Exception as e:
        print(f"Error processing message: {e}")

client = mqtt.Client(protocol=mqtt.MQTTv5)
client.on_connect = on_connect
client.on_message = on_message

def start_mqtt_client():
    try:
        client.connect(MQTT_BROKER, MQTT_PORT, 60)
        client.loop_forever()
    except Exception as e:
        print(f"Error connecting to MQTT broker: {e}")

threading.Thread(target=start_mqtt_client, daemon=True).start()

# Initialize session state
if 'data' not in st.session_state:
    st.session_state.data = pd.DataFrame(columns=['timestamp', 'temperature', 'vibration', 'pressure', 'motor_current', 'power', 'failure'])
    st.session_state.last_slide = datetime.now()
    st.session_state.models = load_models()
    st.session_state.vibration_forecast = None
    st.session_state.power_forecast = None
    st.session_state.pressure_forecast = None

# Layout
st.title("CNC Milling Machine Monitoring Dashboard")

# Create a container for the system status (operating normally / failure warning)
if 'status_message' not in st.session_state:
    st.session_state['status_message'] = st.empty()

# Create 2x2 grid layout
row1_col1, row1_col2 = st.columns(2)
row2_col1, row2_col2 = st.columns(2)

# Add failure prediction section
failure_section = st.container()

def create_temperature_bar(value, min_val, max_val, num_segments=12):
    # Normalize the value
    norm_value = (value - min_val) / (max_val - min_val) * 100
    
    # Calculate segment width
    segment_width = 100 / num_segments
    
    fig = go.Figure()
    
    # Add background shapes to create capsule
    # Center rectangle
    fig.add_shape(
        type="rect",
        x0=0,
        y0=-0.4,
        x1=100,
        y1=0.4,
        fillcolor="rgba(50, 50, 50, 0.2)",
        line=dict(color="rgba(50, 50, 50, 0.5)", width=2),
        layer="below"
    )
    
    # Left cap
    fig.add_shape(
        type="circle",
        x0=-0.4,
        y0=-0.4,
        x1=0.4,
        y1=0.4,
        fillcolor="rgba(50, 50, 50, 0.2)",
        line=dict(color="rgba(50, 50, 50, 0.5)", width=2),
        layer="below"
    )
    
    # Right cap
    fig.add_shape(
        type="circle",
        x0=99.6,
        y0=-0.4,
        x1=100.4,
        y1=0.4,
        fillcolor="rgba(50, 50, 50, 0.2)",
        line=dict(color="rgba(50, 50, 50, 0.5)", width=2),
        layer="below"
    )
    
    # Create segments
    for i in range(num_segments):
        segment_start = i * segment_width
        
        # Determine if segment should be filled
        is_filled = norm_value >= segment_start
        
        if is_filled:
            # Calculate color based on segment position
            # Start with cool green, transition through yellow to hot red
            progress = i / (num_segments - 1)
            if progress < 0.5:  # First half - green to yellow
                green = 255
                red = int(255 * (progress * 2))
                blue = 0
            else:  # Second half - yellow to red
                green = int(255 * (1 - (progress - 0.5) * 2))
                red = 255
                blue = 0
                
            color = f"rgb({red}, {green}, {blue})"
            
            # Add segment with rounded corners for first and last segments
            if i == 0:  # First segment
                fig.add_shape(
                    type="circle",  # Left cap of first segment
                    x0=segment_start,
                    y0=-0.3,
                    x1=segment_start + 0.6,
                    y1=0.3,
                    fillcolor=color,
                    line=dict(color=color, width=0),
                    layer="above"
                )
            
            # Add main segment rectangle
            fig.add_shape(
                type="rect",
                x0=segment_start + (0.3 if i == 0 else 0),
                y0=-0.3,
                x1=segment_start + segment_width * 0.95,
                y1=0.3,
                fillcolor=color,
                line=dict(color=color, width=0),
                layer="above"
            )
            
            if i == num_segments - 1 and norm_value >= 100:  # Last segment if filled
                fig.add_shape(
                    type="circle",  # Right cap of last segment
                    x0=segment_start + segment_width * 0.95 - 0.6,
                    y0=-0.3,
                    x1=segment_start + segment_width * 0.95,
                    y1=0.3,
                    fillcolor=color,
                    line=dict(color=color, width=0),
                    layer="above"
                )
    
    # Add temperature value with color based on level
    progress = norm_value / 100
    if progress < 0.5:
        text_color = "green"
    elif progress < 0.75:
        text_color = "orange"
    else:
        text_color = "red"
    
    # Update layout
    fig.update_layout(
        title={
            'text': f"Temperature: {value:.1f}°C",
            'y':0.85,
            'x':0.5,
            'xanchor': 'center',
            'yanchor': 'top',
            'font': dict(size=16, color=text_color)
        },
        height=100,
        margin=dict(l=10, r=10, t=40, b=10),
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        xaxis=dict(
            showgrid=False,
            zeroline=False,
            showticklabels=False,
            range=[-1, 101],
            fixedrange=True
        ),
        yaxis=dict(
            showgrid=False,
            zeroline=False,
            showticklabels=False,
            range=[-0.5, 0.5],
            fixedrange=True
        ),
        showlegend=False
    )
    
    return fig

def create_line_chart(df, y_col, title, height=300, forecast_data=None):
    fig = go.Figure()
    
    # Add actual data
    fig.add_trace(go.Scatter(
        x=df['timestamp'],
        y=df[y_col],
        mode='lines',
        name='Actual',
        line=dict(width=2, color='blue')
    ))
    
    # Add forecast data if available
    if forecast_data is not None and y_col in ['vibration', 'power', 'pressure'] and len(forecast_data) > 0:
        # Get the last timestamp and value from the actual data
        last_time = df['timestamp'].iloc[-1]
        last_value = df[y_col].iloc[-1]
        
        # Create forecast timestamps (1 minute intervals)
        forecast_times = [last_time + timedelta(minutes=i+1) for i in range(len(forecast_data))]
        
        # Convert forecast_data to a list if it's a numpy array
        if hasattr(forecast_data, 'tolist'):
            forecast_values = forecast_data.tolist()
        else:
            forecast_values = list(forecast_data)
            
        print(f"Plotting {y_col} forecast: {forecast_values}")
        
        # Set forecast color based on the metric
        if y_col == 'vibration':
            forecast_color = 'red'
        elif y_col == 'power':
            forecast_color = 'orange'
        elif y_col == 'pressure':
            forecast_color = 'purple'
        else:
            forecast_color = 'red'
        
        # Add a line trace for the forecast
        fig.add_trace(go.Scatter(
            x=[last_time] + forecast_times,
            y=[last_value] + forecast_values,
            mode='lines',
            name=f'{y_col.capitalize()} Forecast (line)',
            line=dict(color=forecast_color, width=2, dash='dash'),
            showlegend=False
        ))
        
        # Add a scatter trace with markers for the forecast points
        fig.add_trace(go.Scatter(
            x=forecast_times,
            y=forecast_values,
            mode='markers',
            name=f'{y_col.capitalize()} Forecast (10 min)',
            marker=dict(color=forecast_color, size=6, symbol='circle')
        ))
    
    fig.update_layout(
        title=title,
        height=height,
        margin=dict(l=10, r=10, t=50, b=10),
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        xaxis=dict(
            showgrid=True,
            gridwidth=1,
            gridcolor='LightGray',
            title="Time"
        ),
        yaxis=dict(
            showgrid=True,
            gridwidth=1,
            gridcolor='LightGray',
            title=y_col.capitalize()
        ),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="center",
            x=0.5,
            bgcolor="rgba(255, 255, 255, 0.7)",
            bordercolor="LightGray",
            borderwidth=1
        )
    )
    
    return fig

# Initialize placeholder containers
if 'placeholder' not in st.session_state:
    with row1_col1:
        st.session_state['vib_chart'] = st.empty()
    with row1_col2:
        st.session_state['press_chart'] = st.empty()
    with row2_col1:
        st.session_state['power_chart'] = st.empty()
    with row2_col2:
        st.session_state['temp_container'] = st.container()
        with st.session_state['temp_container']:
            st.session_state['temp_gauge'] = st.empty()
            st.session_state['metrics'] = st.empty()
        # New container for failure log (positioned below the summary metrics)
        if 'failure_log' not in st.session_state:
            st.session_state['failure_log'] = pd.DataFrame(columns=["timestamp", "Failure Probability"])
        if 'failure_log_placeholder' not in st.session_state:
            st.session_state['failure_log_placeholder'] = st.empty()

def predict_failure(data):
    """Make failure prediction using the loaded model"""
    if st.session_state.models['failure'] is None:
        return None, None
    
    # Prepare data for prediction
    features = ['temperature', 'vibration', 'pressure', 'motor_current']
    X = data[features].iloc[-1:].copy()  # Get latest readings
    
    try:
        # Make prediction
        prediction = st.session_state.models['failure'].predict(X)
        probability = st.session_state.models['failure'].predict_proba(X)[0, 1]  # Probability of failure
        return prediction[0], probability
    except Exception as e:
        print(f"Error making prediction: {e}")
        return None, None

def predict_vibration(data):
    """Make vibration forecasting using the loaded model"""
    if (st.session_state.models['vibration_forecast'] is None or 
        st.session_state.models['vib_scaler_x'] is None or 
        st.session_state.models['vib_scaler_y'] is None):
        print("Vibration forecasting models not loaded")
        return None
    
    try:
        # We need at least 6 data points for the model
        if len(data) < 6:
            print(f"Not enough data for vibration forecasting (need 6, have {len(data)})")
            return None
            
        # Create input features
        features = ['temperature', 'vibration', 'pressure', 'power']
        n_lags = 6
        
        # Create the feature vector manually instead of using shift()
        # We'll use the data in reverse order
        latest_data = data.iloc[-n_lags:].copy()[features]
        
        if len(latest_data) < n_lags:
            print(f"Not enough data points after filtering (need {n_lags}, have {len(latest_data)})")
            return None
        
        # Create the input row with the current values and lag values
        input_row = {}
        
        # Add the current feature values (from the most recent data point)
        for feat in features:
            if feat != 'vibration':  # Skip vibration as we'll add lags for it
                input_row[feat] = latest_data.iloc[-1][feat]
        
        # Add the lag values for vibration
        # Lag 1 is the previous value, lag 2 is two steps back, etc.
        for lag in range(1, n_lags + 1):
            if lag <= len(latest_data):
                # Use negative indexing to get from newest to oldest
                # -1 is the most recent, -2 is one before that, etc.
                input_row[f'vibration_lag_{lag}'] = latest_data.iloc[-lag]['vibration']
            else:
                print(f"Warning: Not enough history for lag {lag}")
                return None
        
        # Create a dataframe with just this single row of features
        input_df = pd.DataFrame([input_row])
        
        # Get the feature columns in the same order as during training
        feature_cols = [col for col in input_df.columns if '_lag_' in col or col in features if col != 'vibration']
        
        # Make sure all necessary columns are present
        expected_cols = []
        for feat in features:
            if feat != 'vibration':
                expected_cols.append(feat)
        for lag in range(1, n_lags + 1):
            expected_cols.append(f'vibration_lag_{lag}')
        
        missing_cols = [col for col in expected_cols if col not in feature_cols]
        if missing_cols:
            print(f"Missing required columns: {missing_cols}")
            return None
        
        # Print debugging info
        print(f"Feature columns: {feature_cols}")
        print(f"Input data: {input_df[feature_cols].values.tolist()}")
        
        # Scale the input
        X = st.session_state.models['vib_scaler_x'].transform(input_df[feature_cols])
        
        # Make prediction
        predicted_scaled = st.session_state.models['vibration_forecast'].predict(X)
        
        # Inverse transform the prediction
        predicted_vibration = st.session_state.models['vib_scaler_y'].inverse_transform(predicted_scaled)[0]
        
        print(f"Generated vibration forecast: {predicted_vibration}")
        return predicted_vibration
        
    except Exception as e:
        print(f"Error making vibration forecast: {e}")
        import traceback
        traceback.print_exc()
        return None

def predict_power(data):
    """Make power consumption forecasting using the loaded model"""
    if (st.session_state.models['power_forecast'] is None or 
        st.session_state.models['power_scaler_x'] is None or 
        st.session_state.models['power_scaler_y'] is None):
        print("Power forecasting models not loaded")
        return None
    
    try:
        # We need at least 6 data points for the model
        if len(data) < 6:
            print(f"Not enough data for power forecasting (need 6, have {len(data)})")
            return None
            
        # Create input features
        features = ['temperature', 'vibration', 'pressure', 'power']
        n_lags = 6
        
        # Create the feature vector manually instead of using shift()
        # We'll use the data in reverse order
        latest_data = data.iloc[-n_lags:].copy()[features]
        
        if len(latest_data) < n_lags:
            print(f"Not enough data points after filtering (need {n_lags}, have {len(latest_data)})")
            return None
        
        # Create the input row with the current values and lag values
        input_row = {}
        
        # Add the current feature values (from the most recent data point)
        for feat in features:
            if feat != 'power':  # Skip power as we'll add lags for it
                input_row[feat] = latest_data.iloc[-1][feat]
        
        # Add the lag values for power
        # Lag 1 is the previous value, lag 2 is two steps back, etc.
        for lag in range(1, n_lags + 1):
            if lag <= len(latest_data):
                # Use negative indexing to get from newest to oldest
                # -1 is the most recent, -2 is one before that, etc.
                input_row[f'power_lag_{lag}'] = latest_data.iloc[-lag]['power']
            else:
                print(f"Warning: Not enough history for lag {lag}")
                return None
        
        # Create a dataframe with just this single row of features
        input_df = pd.DataFrame([input_row])
        
        # Get the feature columns in the same order as during training
        feature_cols = [col for col in input_df.columns if '_lag_' in col or col in features if col != 'power']
        
        # Make sure all necessary columns are present
        expected_cols = []
        for feat in features:
            if feat != 'power':
                expected_cols.append(feat)
        for lag in range(1, n_lags + 1):
            expected_cols.append(f'power_lag_{lag}')
        
        missing_cols = [col for col in expected_cols if col not in feature_cols]
        if missing_cols:
            print(f"Missing required columns for power forecasting: {missing_cols}")
            return None
        
        # Print debugging info
        print(f"Power feature columns: {feature_cols}")
        print(f"Power input data: {input_df[feature_cols].values.tolist()}")
        
        # Scale the input
        X = st.session_state.models['power_scaler_x'].transform(input_df[feature_cols])
        
        # Make prediction
        predicted_scaled = st.session_state.models['power_forecast'].predict(X)
        
        # Inverse transform the prediction
        predicted_power = st.session_state.models['power_scaler_y'].inverse_transform(predicted_scaled)[0]
        
        print(f"Generated power forecast: {predicted_power}")
        return predicted_power
        
    except Exception as e:
        print(f"Error making power forecast: {e}")
        import traceback
        traceback.print_exc()
        return None

def predict_pressure(data):
    """Make pressure forecasting using the loaded model"""
    if (st.session_state.models['pressure_forecast'] is None or 
        st.session_state.models['pressure_scaler_x'] is None or 
        st.session_state.models['pressure_scaler_y'] is None):
        print("Pressure forecasting models not loaded")
        return None
    
    try:
        # We need at least 6 data points for the model
        if len(data) < 6:
            print(f"Not enough data for pressure forecasting (need 6, have {len(data)})")
            return None
            
        # Create input features
        features = ['temperature', 'vibration', 'pressure', 'power']
        n_lags = 6
        
        # Create the feature vector manually instead of using shift()
        # We'll use the data in reverse order
        latest_data = data.iloc[-n_lags:].copy()[features]
        
        if len(latest_data) < n_lags:
            print(f"Not enough data points after filtering (need {n_lags}, have {len(latest_data)})")
            return None
        
        # Create the input row with the current values and lag values
        input_row = {}
        
        # Add the current feature values (from the most recent data point)
        for feat in features:
            if feat != 'pressure':  # Skip pressure as we'll add lags for it
                input_row[feat] = latest_data.iloc[-1][feat]
        
        # Add the lag values for pressure
        # Lag 1 is the previous value, lag 2 is two steps back, etc.
        for lag in range(1, n_lags + 1):
            if lag <= len(latest_data):
                # Use negative indexing to get from newest to oldest
                # -1 is the most recent, -2 is one before that, etc.
                input_row[f'pressure_lag_{lag}'] = latest_data.iloc[-lag]['pressure']
            else:
                print(f"Warning: Not enough history for lag {lag}")
                return None
        
        # Create a dataframe with just this single row of features
        input_df = pd.DataFrame([input_row])
        
        # Get the feature columns in the same order as during training
        feature_cols = [col for col in input_df.columns if '_lag_' in col or col in features if col != 'pressure']
        
        # Make sure all necessary columns are present
        expected_cols = []
        for feat in features:
            if feat != 'pressure':
                expected_cols.append(feat)
        for lag in range(1, n_lags + 1):
            expected_cols.append(f'pressure_lag_{lag}')
        
        missing_cols = [col for col in expected_cols if col not in feature_cols]
        if missing_cols:
            print(f"Missing required columns for pressure forecasting: {missing_cols}")
            return None
        
        # Print debugging info
        print(f"Pressure feature columns: {feature_cols}")
        print(f"Pressure input data: {input_df[feature_cols].values.tolist()}")
        
        # Scale the input
        X = st.session_state.models['pressure_scaler_x'].transform(input_df[feature_cols])
        
        # Make prediction
        predicted_scaled = st.session_state.models['pressure_forecast'].predict(X)
        
        # Inverse transform the prediction
        predicted_pressure = st.session_state.models['pressure_scaler_y'].inverse_transform(predicted_scaled)[0]
        
        print(f"Generated pressure forecast: {predicted_pressure}")
        return predicted_pressure
        
    except Exception as e:
        print(f"Error making pressure forecast: {e}")
        import traceback
        traceback.print_exc()
        return None

def update_dashboard():
    try:
        # Process new data from the queue
        data_updated = False
        while not data_queue.empty():
            d = data_queue.get()
            new = pd.DataFrame([{
                'timestamp': pd.to_datetime(d['timestamp']),
                'temperature': d['temperature'],
                'vibration': d['vibration'],
                'pressure': d['pressure'],
                'motor_current': d['motor_current'],
                'power': d['power'],
                'failure': d['failure']
            }])
            st.session_state.data = pd.concat([st.session_state.data, new], ignore_index=True)
            data_updated = True

        if not data_updated:
            return

        # Enforce sliding window
        if not st.session_state.data.empty:
            latest_timestamp = st.session_state.data['timestamp'].max()
            window_start = latest_timestamp - pd.Timedelta(minutes=WINDOW_SIZE)
            st.session_state.data = st.session_state.data[
                st.session_state.data['timestamp'] >= window_start
            ].copy()

        df = st.session_state.data

        if not df.empty:
            # Make failure prediction
            prediction, probability = predict_failure(df)
            
            # Make vibration forecast
            vibration_forecast = predict_vibration(df)
            st.session_state.vibration_forecast = vibration_forecast
            
            # Make power forecast
            power_forecast = predict_power(df)
            st.session_state.power_forecast = power_forecast
            
            # Make pressure forecast
            pressure_forecast = predict_pressure(df)
            st.session_state.pressure_forecast = pressure_forecast
            
            # Print debug info
            print(f"Vibration forecast available: {vibration_forecast is not None}")
            if vibration_forecast is not None:
                print(f"Forecast shape: {vibration_forecast.shape if hasattr(vibration_forecast, 'shape') else 'Not an array'}")
            print(f"Power forecast available: {power_forecast is not None}")
            if power_forecast is not None:
                print(f"Forecast shape: {power_forecast.shape if hasattr(power_forecast, 'shape') else 'Not an array'}")
            print(f"Pressure forecast available: {pressure_forecast is not None}")
            if pressure_forecast is not None:
                print(f"Forecast shape: {pressure_forecast.shape if hasattr(pressure_forecast, 'shape') else 'Not an array'}")

            # Keep temperature chart updated first
            current_temp = df['temperature'].iloc[-1]
            st.session_state['temp_gauge'].plotly_chart(
                create_temperature_bar(
                    current_temp,
                    df['temperature'].min(),
                    df['temperature'].max()
                ),
                use_container_width=True
            )

            # Update line charts
            st.session_state['vib_chart'].plotly_chart(
                create_line_chart(df, 'vibration', 'Vibration', forecast_data=vibration_forecast),
                use_container_width=True
            )
            st.session_state['press_chart'].plotly_chart(
                create_line_chart(df, 'pressure', 'Pressure', forecast_data=pressure_forecast),
                use_container_width=True
            )
            st.session_state['power_chart'].plotly_chart(
                create_line_chart(df, 'power', 'Power Consumption', forecast_data=power_forecast),
                use_container_width=True
            )

            # Compute metrics
            energy_consumption = (df['power'] * (1/3600)).sum()
            failure_probability = probability * 100 if probability is not None else 0.0

            # If we have a predicted failure, log it
            if prediction == 1:
                new_failure = {
                    "Timestamp": df['timestamp'].iloc[-1].strftime("%Y-%m-%d %H:%M:%S"),
                    "Failure Probability": f"{failure_probability:.1f}%"
                }
                new_entry = pd.DataFrame([new_failure])
                st.session_state.failure_log = pd.concat([st.session_state.failure_log, new_entry], ignore_index=True)
                # Keep only the last 5
                st.session_state.failure_log = st.session_state.failure_log.tail(5)

            # Build HTML for the recent failure log
            if st.session_state.failure_log.empty:
                log_html = "<p>No failure events logged yet.</p>"
            else:
                log_html = "<ol style='list-style-position: inside; margin: 0; padding-left: 20px; font-size: 0.9rem;'>"
                # reverse order so the most recent is on top
                for _, row in st.session_state.failure_log.iloc[::-1].iterrows():
                    log_html += (
                        f"<li style='margin-bottom: 5px; background-color: #f5f5f5; "
                        "padding: 5px; border-radius: 5px;'>"
                        f"<strong>{row['Timestamp']}</strong> - "
                        f"<span style='color: #d32f2f;'>{row['Failure Probability']}</span>"
                        "</li>"
                    )
                log_html += "</ol>"

            # Prediction
            if prediction == 1:
                status_bg = "#ffcccc"  # Red-ish
                status_color = "red"
                status_text = (
                    f"⚠️ <strong style='color: red;'>High Risk of Failure Detected!</strong><br/>"
                    "Recommended action: Schedule immediate maintenance check</small>"
                )
            else:
                status_bg = "#ccffcc"  # Green-ish
                status_color = "green"
                status_text = (
                    f"✅ System Operating Normally<br/>"
                )

            # Now build the two-column layout:
            #   LEFT COLUMN (50% width) => top row: Failure Risk & Total Energy side-by-side, bottom row: System Status
            #   RIGHT COLUMN (50% width) => the Failure Log
            box_layout = f"""
            <div style="display: flex; gap: 1rem; align-items: stretch; margin-top: 1rem;">

            <!-- LEFT COLUMN -->
            <div style="width: 50%; display: flex; flex-direction: column; gap: 1rem;">
                <!-- Top row: Failure Risk + Total Energy -->
                <div style="display: flex; gap: 1rem;">
                <!-- Failure Risk Box -->
                <div style="
                    flex: 1; 
                    border: 1px solid #EEE; 
                    border-radius: 8px; 
                    padding: 10px; 
                    text-align: center;">
                    <strong>⚠️ Failure Risk</strong><br/>
                    <span style="font-size: 1.2em; font-weight: bold;">{failure_probability:.1f}%</span>
                </div>
                <!-- Total Energy Box -->
                <div style="
                    flex: 1; 
                    border: 1px solid #EEE; 
                    border-radius: 8px; 
                    padding: 10px; 
                    text-align: center;">
                    <strong>⚡ Total Energy</strong><br/>
                    <span style="font-size: 1.2em; font-weight: bold;">{energy_consumption:.1f} Wh</span>
                </div>
                </div>
                <!-- Bottom row: System Status (full width of left column) -->
                <div style="
                border: 1px solid #EEE; 
                border-radius: 8px; 
                padding: 10px; 
                background-color: {status_bg};">
                <strong style="color: {status_color};">{status_text}</strong>
                </div>
            </div>

            <!-- RIGHT COLUMN: Failure Log -->
            <div style="
                width: 50%; 
                border: 1px solid #EEE; 
                border-radius: 8px; 
                padding: 10px;
                text-align: center;
                display: flex;
                flex-direction: column;
                align-items: center;
                justify-content: flex-start;
            ">
                <strong style="font-size: 1.1em; font-weight: bold; margin-bottom: 0.5em; display: block;">
                    📝 Recent Failure Log
                </strong>
                <div style="width: 100%; text-align: left;">
                    {log_html}
                </div>
            </div>
            </div>
            """
            # Finally, display the HTML in the metrics container
            with st.session_state['metrics'].container():
                st.markdown(box_layout, unsafe_allow_html=True)
                
    except Exception as e:
        print(f"Error in update_dashboard: {e}")
# Main loop
if __name__ == "__main__":
    while True:
        update_dashboard()
        time.sleep(0.1)  # Update 10 times per second for smoother animation