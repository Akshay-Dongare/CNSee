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
from sklearn.base import clone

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
                'pressure_forecast': None, 'pressure_scaler_x': None, 'pressure_scaler_y': None,
                'lof_vibration': None, 'lof_pressure': None, 'lof_power': None}
    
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
    
    # LOF anomaly detection model paths
    lof_vibration_path = os.path.join(model_path, 'lof_vibration_model.pkl')
    lof_pressure_path = os.path.join(model_path, 'lof_pressure_model.pkl')
    lof_power_path = os.path.join(model_path, 'lof_power_model.pkl')
    
    # Check which files exist
    print(f"Checking for models in {model_path}:")
    all_paths = [
        failure_model_path, 
        vibration_model_path, x_scaler_path, y_scaler_path,
        power_model_path, power_x_scaler_path, power_y_scaler_path,
        pressure_model_path, pressure_x_scaler_path, pressure_y_scaler_path,
        lof_vibration_path, lof_pressure_path, lof_power_path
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
            
        # Load LOF anomaly detection models
        if os.path.exists(lof_vibration_path):
            models['lof_vibration'] = joblib.load(lof_vibration_path)
            print("LOF vibration anomaly detection model loaded successfully!")
        else:
            print(f"Warning: LOF vibration model not found at '{lof_vibration_path}'")
            models['lof_vibration'] = None
            
        if os.path.exists(lof_pressure_path):
            models['lof_pressure'] = joblib.load(lof_pressure_path)
            print("LOF pressure anomaly detection model loaded successfully!")
        else:
            print(f"Warning: LOF pressure model not found at '{lof_pressure_path}'")
            models['lof_pressure'] = None
            
        if os.path.exists(lof_power_path):
            models['lof_power'] = joblib.load(lof_power_path)
            print("LOF power anomaly detection model loaded successfully!")
        else:
            print(f"Warning: LOF power model not found at '{lof_power_path}'")
            models['lof_power'] = None
        
        return models
    except Exception as e:
        print(f"Error loading models: {e}")
        import traceback
        traceback.print_exc()
        return {'failure': None, 
                'vibration_forecast': None, 'vib_scaler_x': None, 'vib_scaler_y': None,
                'power_forecast': None, 'power_scaler_x': None, 'power_scaler_y': None,
                'pressure_forecast': None, 'pressure_scaler_x': None, 'pressure_scaler_y': None,
                'lof_vibration': None, 'lof_pressure': None, 'lof_power': None}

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
    
    # Anomaly detection variables
    st.session_state.vibration_anomalies = None
    st.session_state.anomaly_scores = None
    st.session_state.pressure_anomalies = None
    st.session_state.pressure_anomaly_scores = None
    st.session_state.power_anomalies = None
    st.session_state.power_anomaly_scores = None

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

def detect_vibration_anomalies(data):
    """Detect anomalies in vibration data using the LOF model"""
    if st.session_state.models['lof_vibration'] is None:
        print("LOF vibration model not loaded")
        return None, None
    
    try:
        # Make sure we have data
        if len(data) == 0:
            return None, None
            
        # Extract vibration data as a column vector for LOF
        vibration_values = data['vibration'].values.reshape(-1, 1)
        
        # Skip anomaly detection if we have too few points
        if len(vibration_values) < 5:
            print(f"Too few points ({len(vibration_values)}) for reliable anomaly detection")
            return np.zeros(len(vibration_values), dtype=bool), np.zeros(len(vibration_values))
        
        # Check if model was trained with novelty=True or novelty=False
        try:
            # For models trained with novelty=True
            anomalies = st.session_state.models['lof_vibration'].predict(vibration_values) == -1
            
            # Get anomaly scores
            scores = st.session_state.models['lof_vibration'].decision_function(vibration_values)
            
        except AttributeError:
            # For models trained with novelty=False (default)
            # Clone the model to avoid modifying the original
            lof_model = clone(st.session_state.models['lof_vibration'])
            
            # Adjust n_neighbors if needed
            n_samples = len(vibration_values)
            if hasattr(lof_model, 'n_neighbors') and lof_model.n_neighbors >= n_samples:
                # Set to half the data points or n_samples - 1, whichever is smaller but at least 2
                new_n_neighbors = max(2, min(n_samples - 1, n_samples // 2))
                print(f"Adjusting n_neighbors from {lof_model.n_neighbors} to {new_n_neighbors} for {n_samples} data points")
                lof_model.n_neighbors = new_n_neighbors
            
            # Use fit_predict which only works on the data it's fitted on
            print("Using fit_predict as LOF model was trained with novelty=False")
            anomalies = lof_model.fit_predict(vibration_values) == -1
            
            # Get the negative outlier factor directly from the model
            scores = lof_model.negative_outlier_factor_
        
        print(f"Detected {sum(anomalies)} vibration anomalies out of {len(data)} points")
        return anomalies, scores
        
    except Exception as e:
        print(f"Error detecting vibration anomalies: {e}")
        import traceback
        traceback.print_exc()
        return None, None

def detect_pressure_anomalies(data):
    """Detect anomalies in pressure data using the LOF model"""
    if st.session_state.models['lof_pressure'] is None:
        print("LOF pressure model not loaded")
        return None, None
    
    try:
        # Make sure we have data
        if len(data) == 0:
            return None, None
            
        # Extract pressure data as a column vector for LOF
        pressure_values = data['pressure'].values.reshape(-1, 1)
        
        # Skip anomaly detection if we have too few points
        if len(pressure_values) < 5:
            print(f"Too few points ({len(pressure_values)}) for reliable pressure anomaly detection")
            return np.zeros(len(pressure_values), dtype=bool), np.zeros(len(pressure_values))
        
        # Check if model was trained with novelty=True or novelty=False
        try:
            # For models trained with novelty=True
            anomalies = st.session_state.models['lof_pressure'].predict(pressure_values) == -1
            
            # Get anomaly scores
            scores = st.session_state.models['lof_pressure'].decision_function(pressure_values)
            
        except AttributeError:
            # For models trained with novelty=False (default)
            # Clone the model to avoid modifying the original
            lof_model = clone(st.session_state.models['lof_pressure'])
            
            # Adjust n_neighbors if needed
            n_samples = len(pressure_values)
            if hasattr(lof_model, 'n_neighbors') and lof_model.n_neighbors >= n_samples:
                # Set to half the data points or n_samples - 1, whichever is smaller but at least 2
                new_n_neighbors = max(2, min(n_samples - 1, n_samples // 2))
                print(f"Adjusting n_neighbors from {lof_model.n_neighbors} to {new_n_neighbors} for {n_samples} data points")
                lof_model.n_neighbors = new_n_neighbors
            
            # Use fit_predict which only works on the data it's fitted on
            print("Using fit_predict as LOF model was trained with novelty=False")
            anomalies = lof_model.fit_predict(pressure_values) == -1
            
            # Get the negative outlier factor directly from the model
            scores = lof_model.negative_outlier_factor_
        
        print(f"Detected {sum(anomalies)} pressure anomalies out of {len(data)} points")
        return anomalies, scores
        
    except Exception as e:
        print(f"Error detecting pressure anomalies: {e}")
        import traceback
        traceback.print_exc()
        return None, None

def detect_power_anomalies(data):
    """Detect anomalies in power consumption data using the LOF model"""
    if st.session_state.models['lof_power'] is None:
        print("LOF power model not loaded")
        return None, None
    
    try:
        # Make sure we have data
        if len(data) == 0:
            return None, None
            
        # Extract power data as a column vector for LOF
        power_values = data['power'].values.reshape(-1, 1)
        
        # Skip anomaly detection if we have too few points
        if len(power_values) < 5:
            print(f"Too few points ({len(power_values)}) for reliable power anomaly detection")
            return np.zeros(len(power_values), dtype=bool), np.zeros(len(power_values))
        
        # Check if model was trained with novelty=True or novelty=False
        try:
            # For models trained with novelty=True
            anomalies = st.session_state.models['lof_power'].predict(power_values) == -1
            
            # Get anomaly scores
            scores = st.session_state.models['lof_power'].decision_function(power_values)
            
        except AttributeError:
            # For models trained with novelty=False (default)
            # Clone the model to avoid modifying the original
            lof_model = clone(st.session_state.models['lof_power'])
            
            # Adjust n_neighbors if needed
            n_samples = len(power_values)
            if hasattr(lof_model, 'n_neighbors') and lof_model.n_neighbors >= n_samples:
                # Set to half the data points or n_samples - 1, whichever is smaller but at least 2
                new_n_neighbors = max(2, min(n_samples - 1, n_samples // 2))
                print(f"Adjusting n_neighbors from {lof_model.n_neighbors} to {new_n_neighbors} for {n_samples} data points")
                lof_model.n_neighbors = new_n_neighbors
            
            # Use fit_predict which only works on the data it's fitted on
            print("Using fit_predict as LOF power model was trained with novelty=False")
            anomalies = lof_model.fit_predict(power_values) == -1
            
            # Get the negative outlier factor directly from the model
            scores = lof_model.negative_outlier_factor_
        
        print(f"Detected {sum(anomalies)} power anomalies out of {len(data)} points")
        return anomalies, scores
        
    except Exception as e:
        print(f"Error detecting power anomalies: {e}")
        import traceback
        traceback.print_exc()
        return None, None

def create_line_chart(df, y_col, title, height=300, forecast_data=None, anomalies=None, anomaly_scores=None):
    fig = go.Figure()
    
    # Add actual data
    fig.add_trace(go.Scatter(
        x=df['timestamp'],
        y=df[y_col],
        mode='lines',
        name='Actual',
        line=dict(width=2, color='blue')
    ))
    
    # Add anomaly points if available 
    if anomalies is not None:
        # Create a mask of the anomalous points
        anomaly_indices = np.where(anomalies)[0]
        
        if len(anomaly_indices) > 0:
            anomaly_x = df['timestamp'].iloc[anomaly_indices]
            anomaly_y = df[y_col].iloc[anomaly_indices]
            
            # Set color scheme based on the metric type
            if y_col == 'vibration':
                colorscale = 'YlOrRd_r'  # Yellow-Orange-Red
                marker_color = 'red'
                colorbar_title = "Vibration<br>Anomaly<br>Score"
                hover_prefix = "Vibration"
            elif y_col == 'pressure':
                colorscale = 'Blues_r'  # Blues
                marker_color = 'darkblue'
                colorbar_title = "Pressure<br>Anomaly<br>Score"
                hover_prefix = "Pressure"
            elif y_col == 'power':
                colorscale = 'Purples_r'  # Purples
                marker_color = 'darkviolet'
                colorbar_title = "Power<br>Anomaly<br>Score"
                hover_prefix = "Power"
            else:
                colorscale = 'Greys_r'  # Default
                marker_color = 'grey'
                colorbar_title = "Anomaly<br>Score"
                hover_prefix = y_col.capitalize()
            
            # If we have anomaly scores, use them to color-code the points
            if anomaly_scores is not None:
                # Get scores for anomalous points only
                anomaly_point_scores = anomaly_scores[anomaly_indices]
                
                # Create a colorscale based on severity
                # Lower scores = more anomalous = more intense color
                fig.add_trace(go.Scatter(
                    x=anomaly_x,
                    y=anomaly_y,
                    mode='markers',
                    name='Anomalies',
                    marker=dict(
                        color=anomaly_point_scores,
                        colorscale=colorscale,
                        size=10,
                        symbol='circle',
                        line=dict(color='black', width=1),
                        showscale=True,
                        colorbar=dict(
                            title=colorbar_title,
                            thickness=15,
                            len=0.7,
                            tickvals=[-0.5, -0.3, -0.1],
                            ticktext=["Severe", "Moderate", "Mild"]
                        )
                    ),
                    hovertemplate=f'<b>Time</b>: %{{x}}<br><b>{hover_prefix}</b>: %{{y:.4f}}<br><b>Anomaly Score</b>: %{{marker.color:.4f}}'
                ))
            else:
                # Just use a single color for anomalies if no scores available
                fig.add_trace(go.Scatter(
                    x=anomaly_x,
                    y=anomaly_y,
                    mode='markers',
                    name='Anomalies',
                    marker=dict(
                        color=marker_color,
                        size=10,
                        symbol='circle',
                        line=dict(color='black', width=1)
                    )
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
            forecast_color = 'darkviolet'
        elif y_col == 'pressure':
            forecast_color = 'darkblue'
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
            st.session_state['failure_log'] = pd.DataFrame(columns=["Timestamp", "Failure Probability"])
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
            
            # Detect vibration anomalies
            vibration_anomalies, scores = detect_vibration_anomalies(df)
            st.session_state.vibration_anomalies = vibration_anomalies
            st.session_state.anomaly_scores = scores
            
            # Detect pressure anomalies
            pressure_anomalies, pressure_scores = detect_pressure_anomalies(df)
            st.session_state.pressure_anomalies = pressure_anomalies
            st.session_state.pressure_anomaly_scores = pressure_scores
            
            # Detect power anomalies
            power_anomalies, power_scores = detect_power_anomalies(df)
            st.session_state.power_anomalies = power_anomalies
            st.session_state.power_anomaly_scores = power_scores
            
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
            print(f"Vibration anomalies detected: {vibration_anomalies is not None and sum(vibration_anomalies) > 0}")
            if scores is not None and vibration_anomalies is not None and sum(vibration_anomalies) > 0:
                anomaly_indices = np.where(vibration_anomalies)[0]
                anomaly_point_scores = scores[anomaly_indices]
                print(f"Anomaly scores range: {anomaly_point_scores.min():.4f} to {anomaly_point_scores.max():.4f}")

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
                create_line_chart(df, 'vibration', 'Vibration', forecast_data=vibration_forecast, anomalies=vibration_anomalies, anomaly_scores=scores),
                use_container_width=True
            )
            st.session_state['press_chart'].plotly_chart(
                create_line_chart(df, 'pressure', 'Pressure', forecast_data=pressure_forecast, anomalies=pressure_anomalies, anomaly_scores=pressure_scores),
                use_container_width=True
            )
            st.session_state['power_chart'].plotly_chart(
                create_line_chart(df, 'power', 'Power Consumption', forecast_data=power_forecast, anomalies=power_anomalies, anomaly_scores=power_scores),
                use_container_width=True
            )

            # Compute metrics
            energy_consumption = (df['power'] * (1/3600)).sum()
            failure_probability = probability * 100 if probability is not None else 0.0
            
            # Count anomalies
            vibration_anomaly_count = sum(vibration_anomalies) if vibration_anomalies is not None else 0
            pressure_anomaly_count = sum(pressure_anomalies) if pressure_anomalies is not None else 0 
            power_anomaly_count = sum(power_anomalies) if power_anomalies is not None else 0
            total_anomaly_count = vibration_anomaly_count + pressure_anomaly_count + power_anomaly_count

            # If we have a predicted failure, log it
            if prediction == 1 or failure_probability > 80:  # Log high probability even if not classified as failure
                new_failure = {
                    "Timestamp": df['timestamp'].iloc[-1].strftime("%Y-%m-%d %H:%M:%S"),
                    "Failure Probability": f"{failure_probability:.1f}%"
                }
                new_entry = pd.DataFrame([new_failure])
                st.session_state.failure_log = pd.concat([st.session_state.failure_log, new_entry], ignore_index=True)
                # Keep only the last 5
                st.session_state.failure_log = st.session_state.failure_log.tail(5)
                
            # Display the metrics using Streamlit's native components
            with st.session_state['metrics'].container():
                # Use a flat layout with no nested columns
                col1, col2 = st.columns(2)
                
                # Left column - Metrics and Status
                with col1:
                    # Display metrics as a single element
                    metrics_html = f"""
                    <div style="display: flex; justify-content: space-between; margin-bottom: 15px;">
                        <div style="text-align: center; padding: 10px; background-color: #f8f9fa; border-radius: 5px; width: 48%;">
                            <div style="font-weight: bold; color: #6c757d;">⚠️ Failure Risk</div>
                            <div style="font-size: 1.5rem; font-weight: bold;">{failure_probability:.1f}%</div>
                        </div>
                        <div style="text-align: center; padding: 10px; background-color: #f8f9fa; border-radius: 5px; width: 48%;">
                            <div style="font-weight: bold; color: #6c757d;">⚡ Total Energy</div>
                            <div style="font-size: 1.5rem; font-weight: bold;">{energy_consumption:.1f} Wh</div>
                        </div>
                    </div>
                    """
                    st.markdown(metrics_html, unsafe_allow_html=True)
                    
                    # Anomaly Detection Section (full width)
                    st.markdown("### 🔍 Anomaly Detection")
                    
                    # Display anomaly counts with HTML
                    anomaly_html = f"""
                    <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 15px;">
                        <div style="text-align: center; flex: 1;">
                            <span style="color: {"red" if vibration_anomaly_count > 0 else "gray"}; font-weight: bold; font-size: 1.2rem;">
                                🔴 {vibration_anomaly_count}
                            </span><br>
                            <span style="font-size: 0.9rem;">Vibration</span>
                        </div>
                        <div style="text-align: center; flex: 1;">
                            <span style="color: {"darkblue" if pressure_anomaly_count > 0 else "gray"}; font-weight: bold; font-size: 1.2rem;">
                                🔵 {pressure_anomaly_count}
                            </span><br>
                            <span style="font-size: 0.9rem;">Pressure</span>
                        </div>
                        <div style="text-align: center; flex: 1;">
                            <span style="color: {"darkviolet" if power_anomaly_count > 0 else "gray"}; font-weight: bold; font-size: 1.2rem;">
                                🟣 {power_anomaly_count}
                            </span><br>
                            <span style="font-size: 0.9rem;">Power</span>
                        </div>
                    </div>
                    """
                    st.markdown(anomaly_html, unsafe_allow_html=True)
                    
                    # System Status
                    if prediction == 1:
                        st.error("⚠️ **High Risk of Failure Detected!** Recommended action: Schedule immediate maintenance check")
                    else:
                        st.success("✅ **System Operating Normally**")
                
                # Right column - Failure Log
                with col2:
                    # Recent Failure Log
                    st.markdown("### 📝 Recent Failure Log")
                    if st.session_state.failure_log.empty:
                        st.write("No failure events logged yet.")
                    else:
                        # Create a more attractive display for the failure log
                        styled_log = st.session_state.failure_log.copy()
                        # Make sure we only have the expected columns
                        if "Timestamp" in styled_log.columns and "Failure Probability" in styled_log.columns:
                            # Convert to the desired format
                            formatted_log = styled_log[["Timestamp", "Failure Probability"]]
                            # Display the failure log as a table
                            st.dataframe(
                                formatted_log.iloc[::-1],  # Reverse order, newest on top
                                hide_index=True,
                                use_container_width=True
                            )
                        else:
                            # Fallback if columns are missing
                            st.write("Failure log format is inconsistent. Please check the data structure.")
                
    except Exception as e:
        print(f"Error in update_dashboard: {e}")
        import traceback
        traceback.print_exc()

# Main loop
if __name__ == "__main__":
    while True:
        update_dashboard()
        time.sleep(0.1)  # Update 10 times per second for smoother animation