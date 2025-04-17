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
import xgboost as xgb
import pickle
import os

# Config
MQTT_BROKER = "localhost"
MQTT_PORT = 1883
MQTT_TOPIC = "machine/data"
VOLTAGE = 110
WINDOW_SIZE = 60  # 60 minutes
SLIDE_STEP = 5    # 5 minutes
FORECAST_STEPS = 10  # Number of steps to forecast into the future

# Temperature thresholds for color changes
TEMP_THRESHOLDS = {
    "normal": 60,  # Below this is normal (green)
    "warning": 80, # Below this is warning (yellow)
    # Above warning is danger (red)
}

# Load the trained model
@st.cache_resource
def load_model():
    try:
        model = joblib.load('random_forest_model.joblib')
        print("Model loaded successfully!")
        return model
    except Exception as e:
        print(f"Error loading model: {e}")
        return None

# Load the vibration forecasting model
@st.cache_resource
def load_vibration_forecast_model():
    """Load the XGBoost model and scalers for vibration forecasting"""
    try:
        # Define model paths relative to script location for better compatibility
        script_dir = os.path.dirname(os.path.abspath(__file__))
        print(f"Script directory: {script_dir}")
        
        # Try multiple possible locations for the models
        possible_model_dirs = [
            os.path.join(script_dir, "models"),  # Same directory as script
            "models",                          # Relative to working directory
            os.path.abspath("models"),         # Absolute path from working directory
            os.path.join(os.getcwd(), "models")  # Explicit working directory
        ]
        
        # Try to find model files in possible locations
        model_file = "vibration_forecasting_xgboost_6steps.json"
        scaler_x_file = "vibration_scaler_xgboost_x.pkl"
        scaler_y_file = "vibration_scaler_xgboost_y.pkl"
        
        model_path = None
        scaler_x_path = None
        scaler_y_path = None
        
        # Check all possible directories
        for model_dir in possible_model_dirs:
            print(f"Checking directory: {model_dir}")
            if os.path.exists(model_dir):
                temp_model_path = os.path.join(model_dir, model_file)
                temp_scaler_x_path = os.path.join(model_dir, scaler_x_file)
                temp_scaler_y_path = os.path.join(model_dir, scaler_y_file)
                
                if os.path.exists(temp_model_path):
                    model_path = temp_model_path
                    print(f"Found model at: {model_path}")
                
                if os.path.exists(temp_scaler_x_path):
                    scaler_x_path = temp_scaler_x_path
                    print(f"Found scaler X at: {scaler_x_path}")
                
                if os.path.exists(temp_scaler_y_path):
                    scaler_y_path = temp_scaler_y_path
                    print(f"Found scaler Y at: {scaler_y_path}")
                
                # If all files are found, break the loop
                if model_path and scaler_x_path and scaler_y_path:
                    break
        
        if not model_path or not scaler_x_path or not scaler_y_path:
            print("Could not find all required model files")
            print(f"Model path found: {model_path}")
            print(f"Scaler X path found: {scaler_x_path}")
            print(f"Scaler Y path found: {scaler_y_path}")
            return None, None, None
            
        # Load the model
        import xgboost as xgb
        import joblib
        
        # Try loading the model as a Booster
        model = None
        try:
            model = xgb.Booster()
            model.load_model(model_path)
            print("Successfully loaded XGBoost model as Booster")
        except Exception as e:
            print(f"Failed to load as Booster: {e}")
            
            # If Booster failed, try as XGBRegressor
            try:
                model = xgb.XGBRegressor()
                model.load_model(model_path)
                print("Successfully loaded XGBoost model as XGBRegressor")
            except Exception as e2:
                print(f"Failed to load as XGBRegressor: {e2}")
                print("Could not load the model in any format")
                return None, None, None
        
        if model is None:
            print("Failed to load the model")
            return None, None, None
            
        # Load scalers
        scaler_x = None
        scaler_y = None
        
        try:
            scaler_x = joblib.load(scaler_x_path)
            print("Successfully loaded scaler_x")
        except Exception as e:
            print(f"Failed to load scaler_x: {e}")
            
        try:
            scaler_y = joblib.load(scaler_y_path)
            print("Successfully loaded scaler_y")
        except Exception as e:
            print(f"Failed to load scaler_y: {e}")
            
        if scaler_x is None or scaler_y is None:
            print("Failed to load one or both scalers")
            return None, None, None
            
        print("Successfully loaded all components: model, scaler_x, scaler_y")
        return model, scaler_x, scaler_y
    
    except Exception as e:
        print(f"Error loading vibration forecast model: {e}")
        import traceback
        traceback.print_exc()
        return None, None, None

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
    st.session_state.model = load_model()
    st.session_state.vib_forecast_model, st.session_state.scaler_x, st.session_state.scaler_y = load_vibration_forecast_model()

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

def create_line_chart(df, y_col, title, height=300, prediction_data=None):
    fig = go.Figure()
    
    # Add real-time data trace
    fig.add_trace(go.Scatter(
        x=df.index,
        y=df[y_col],
        mode='lines',
        name=y_col,
        line=dict(width=2)
    ))
    
    # Add predictions if provided and y_col is 'vibration'
    if prediction_data is not None and y_col == 'vibration':
        print(f"Adding prediction trace with {len(prediction_data['timestamp'])} points")
        
        try:
            # Make sure these are both lists
            all_x = [df.index[-1]] + prediction_data['timestamp']
            all_y = [df[y_col].iloc[-1]] + list(prediction_data['prediction'])
            
            fig.add_trace(go.Scatter(
                x=all_x,
                y=all_y,
                mode='lines',
                name='Forecast',
                line=dict(
                    width=2,
                    color='red',
                    dash='dash'
                )
            ))
        except Exception as e:
            print(f"Error adding prediction trace: {e}")
            import traceback
            traceback.print_exc()
    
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
            title=y_col
        ),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1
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
    if st.session_state.model is None:
        return None, None
    
    # Prepare data for prediction
    features = ['temperature', 'vibration', 'pressure', 'motor_current']
    X = data[features].iloc[-1:].copy()  # Get latest readings
    
    try:
        # Make prediction
        prediction = st.session_state.model.predict(X)
        probability = st.session_state.model.predict_proba(X)[0, 1]  # Probability of failure
        return prediction[0], probability
    except Exception as e:
        print(f"Error making prediction: {e}")
        return None, None

def predict_vibration_forecast(df):
    """Predict vibration forecast using the loaded XGBoost model"""
    if df is None or len(df) < 7:
        print(f"Not enough data points for prediction: {len(df) if df is not None else 0}")
        return None, None
    
    # Use the already loaded model and scalers from session state
    if not hasattr(st.session_state, 'vib_forecast_model') or st.session_state.vib_forecast_model is None or \
       not hasattr(st.session_state, 'scaler_x') or st.session_state.scaler_x is None or \
       not hasattr(st.session_state, 'scaler_y') or st.session_state.scaler_y is None:
        print("No forecast model available in session state")
        return None, None
    
    model = st.session_state.vib_forecast_model
    scaler_x = st.session_state.scaler_x
    scaler_y = st.session_state.scaler_y
    
    try:
        print(f"Data shape for prediction: {df.shape}, columns: {list(df.columns)}")
        
        # Check required columns
        required_columns = ['vibration', 'temperature', 'pressure']
        missing_columns = [col for col in required_columns if col not in df.columns]
        
        if missing_columns:
            print(f"Missing required columns: {missing_columns}")
            return None, None
        
        # Create power column if missing
        if 'power' not in df.columns and 'motor_current' in df.columns:
            print("Calculating power from motor_current")
            df['power'] = df['motor_current'] * VOLTAGE
        elif 'power' not in df.columns:
            print("Power column missing and cannot be calculated")
            return None, None
            
        # Ensure we have at least 7 data points
        if len(df) < 7:
            print(f"Not enough data points, need at least 7, got {len(df)}")
            return None, None
        
        # Get the latest 7 data points for prediction
        latest_data = df.tail(7).copy()
        print(f"Latest data shape: {latest_data.shape}")
        
        # Create feature dataframe (use the same features that model was trained on)
        features = latest_data[['temperature', 'vibration', 'pressure', 'power']].copy()
        
        # Create lagged features for vibration (t-1, t-2, ..., t-6)
        for i in range(1, 7):
            col_name = f'vibration_lag_{i}'
            features[col_name] = features['vibration'].shift(i)
        
        # Drop the rows with NaN values (first 5 rows due to lag features)
        features = features.dropna()
        print(f"Features shape after adding lags: {features.shape}")
        
        if features.empty:
            print("No valid features after creating lags")
            return None, None
        
        # Get the last record for prediction
        X = features.iloc[-1:].drop('vibration', axis=1)
        print(f"Input features: {X.columns.tolist()}")
        print(f"X shape: {X.shape}")
        
        # Ensure all expected feature columns are present
        expected_features = ['temperature', 'pressure', 'power', 
                             'vibration_lag_1', 'vibration_lag_2', 'vibration_lag_3', 
                             'vibration_lag_4', 'vibration_lag_5', 'vibration_lag_6']
        
        missing_features = [f for f in expected_features if f not in X.columns]
        if missing_features:
            print(f"Warning: Missing expected features: {missing_features}")
            # Add missing features with 0 values
            for feature in missing_features:
                X[feature] = 0
                
        # Ensure features are in the correct order
        X = X[expected_features]
        print(f"Final features: {X.columns.tolist()}")
        
        # Scale the features
        X_scaled = scaler_x.transform(X)
        
        # Make predictions
        try:
            # Get prediction using booster or regressor
            predictions_scaled = None
            
            # First try with DMatrix (for Booster)
            try:
                import xgboost as xgb
                print("Creating DMatrix from X_scaled with shape:", X_scaled.shape)
                dmatrix = xgb.DMatrix(X_scaled)
                predictions_scaled = model.predict(dmatrix)
                print("Successfully predicted using Booster with DMatrix")
            except Exception as e:
                print(f"Failed to predict with DMatrix: {e}")
                
                # If DMatrix approach fails, try direct predict (for XGBRegressor)
                try:
                    predictions_scaled = model.predict(X_scaled)
                    print("Successfully predicted using XGBRegressor")
                except Exception as e2:
                    print(f"Also failed with XGBRegressor: {e2}")
                    return None, None
            
            if predictions_scaled is None:
                print("Both prediction approaches failed")
                return None, None
                
            print(f"Prediction shape: {predictions_scaled.shape if hasattr(predictions_scaled, 'shape') else 'scalar'}")
            
            # Reshape if needed for inverse transform
            if len(predictions_scaled.shape) == 1:
                predictions_scaled = predictions_scaled.reshape(-1, 1)
                
            # Inverse transform the predictions
            predictions = scaler_y.inverse_transform(predictions_scaled)
            
            # Check how many steps were predicted
            predicted_count = predictions.shape[1] if len(predictions.shape) > 1 else 1
            if predicted_count < FORECAST_STEPS:
                print(f"Warning: Model predicted {predicted_count} steps, but {FORECAST_STEPS} were expected")
                print("Will extend prediction to match FORECAST_STEPS")
            
            # Get the last timestamp and create future timestamps
            last_timestamp = df.index[-1]
            timestamps = []
            for i in range(1, FORECAST_STEPS + 1):
                # Assuming data is in minutes, add i minutes to last timestamp
                next_timestamp = last_timestamp + pd.Timedelta(minutes=i)
                timestamps.append(next_timestamp)
            
            # Make a smooth transition from actual to predicted
            last_actual_value = df['vibration'].iloc[-1]
            
            # Get the predicted values and ensure they match FORECAST_STEPS
            if len(predictions.shape) > 1:
                predicted_values = predictions[0]
            else:
                predicted_values = predictions  # If predictions is 1D
                
            # If predictions shape is smaller than FORECAST_STEPS, extend it
            if len(predicted_values) < FORECAST_STEPS:
                extended_values = np.zeros(FORECAST_STEPS)
                extended_values[:len(predicted_values)] = predicted_values
                
                # Fill remaining with last predicted value or trend extrapolation
                if len(predicted_values) > 0:
                    last_pred = predicted_values[-1]
                    
                    # If more than one prediction, calculate trend for extrapolation
                    if len(predicted_values) > 1:
                        trend = (predicted_values[-1] - predicted_values[-2]) * 0.8  # Dampened trend
                        for i in range(len(predicted_values), FORECAST_STEPS):
                            step = i - len(predicted_values) + 1
                            extended_values[i] = last_pred + (trend * step)
                            # Ensure realistic values
                            extended_values[i] = max(0, min(10, extended_values[i]))
                    else:
                        # Just use last value if only one prediction
                        extended_values[len(predicted_values):] = last_pred
                        
                predicted_values = extended_values
            elif len(predicted_values) > FORECAST_STEPS:
                # If we have more predictions than needed, trim
                predicted_values = predicted_values[:FORECAST_STEPS]
            
            # Ensure smooth transition from actual to predicted values
            # Create transition factor from 0 to 1 for the first prediction
            transition_factor = 0.3
            predicted_values[0] = last_actual_value * (1 - transition_factor) + predicted_values[0] * transition_factor
            
            print(f"Generated {len(timestamps)} timestamps and {len(predicted_values)} prediction values")
            print(f"Timestamps: {timestamps}")
            print(f"Predicted values: {predicted_values}")
            
            return timestamps, predicted_values.flatten().tolist()
            
        except Exception as e:
            print(f"Error during prediction process: {e}")
            import traceback
            traceback.print_exc()
            return None, None
        
    except Exception as e:
        print(f"Error in predict_vibration_forecast: {e}")
        import traceback
        traceback.print_exc()
        return None, None

def simple_vibration_forecast(df):
    """Simple statistical forecast when ML model is not available"""
    if df is None or len(df) < 5:
        print("Not enough data for simple forecast")
        return None, None
    
    try:
        # Get the last 5 vibration values
        recent_values = df['vibration'].tail(5).values
        
        # Calculate average rate of change
        changes = np.diff(recent_values)
        avg_change = np.mean(changes)
        
        # Get the last timestamp and vibration value
        last_timestamp = df.index[-1]
        last_value = df['vibration'].iloc[-1]
        
        # Create forecast
        timestamps = []
        values = []
        
        # Generate forecast points based on FORECAST_STEPS
        for i in range(1, FORECAST_STEPS + 1):
            next_timestamp = last_timestamp + pd.Timedelta(minutes=i)
            # Simple linear extrapolation with some dampening to prevent unrealistic values
            dampen_factor = 0.9 ** i  # Decrease effect over time
            next_value = last_value + (avg_change * i * dampen_factor)
            
            # Ensure values stay in reasonable range (0-10)
            next_value = max(0, min(10, next_value))
            
            timestamps.append(next_timestamp)
            values.append(next_value)
        
        print(f"Simple forecast generated {len(timestamps)} points")
        return timestamps, values
    except Exception as e:
        print(f"Error in simple forecast: {e}")
        return None, None

def update_dashboard():
    global data_queue
    
    try:
        new_data = False
        # Get all available data from the queue
        while not data_queue.empty():
            try:
                data_point = data_queue.get_nowait()
                if data_point is not None:
                    # Process data point
                    if "df" not in st.session_state:
                        # Convert timestamp string to datetime before setting as index
                        data_point["timestamp"] = pd.to_datetime(data_point["timestamp"])
                        st.session_state["df"] = pd.DataFrame([data_point])
                        st.session_state["df"].set_index("timestamp", inplace=True)
                    else:
                        # Add new data point to DataFrame
                        new_df = pd.DataFrame([data_point])
                        # Convert timestamp string to datetime before setting as index
                        new_df["timestamp"] = pd.to_datetime(new_df["timestamp"])
                        new_df.set_index("timestamp", inplace=True)
                        st.session_state["df"] = pd.concat([st.session_state["df"], new_df])
                    
                    # Keep only the last X minutes
                    if len(st.session_state["df"]) > 0:
                        last_time = st.session_state["df"].index.max()
                        cutoff_time = last_time - pd.Timedelta(minutes=60)  # Keep last hour
                        st.session_state["df"] = st.session_state["df"][st.session_state["df"].index >= cutoff_time]
                    
                    new_data = True
            except queue.Empty:
                break
        
        if new_data and "df" in st.session_state and not st.session_state["df"].empty:
            df = st.session_state["df"].copy()
            
            # Generate vibration forecast only if model and scalers are available
            prediction_data = None
            if hasattr(st.session_state, 'vib_forecast_model') and st.session_state.vib_forecast_model is not None and \
               hasattr(st.session_state, 'scaler_x') and st.session_state.scaler_x is not None and \
               hasattr(st.session_state, 'scaler_y') and st.session_state.scaler_y is not None:
                timestamps, predicted_values = predict_vibration_forecast(df)
                if timestamps is not None and predicted_values is not None:
                    prediction_data = {
                        "timestamp": timestamps,
                        "prediction": predicted_values
                    }
                    print(f"Forecast data ready with {len(timestamps)} points")
            else:
                print("ML model not available, using simple forecast")
                timestamps, predicted_values = simple_vibration_forecast(df)
                if timestamps is not None and predicted_values is not None:
                    prediction_data = {
                        "timestamp": timestamps,
                        "prediction": predicted_values
                    }
                    print(f"Simple forecast data ready with {len(timestamps)} points")
                else:
                    print("Simple forecast failed, no forecast will be shown")

            # Make prediction
            prediction, probability = predict_failure(df)

            # Keep temperature chart updated first
            current_temp = df["temperature"].iloc[-1]
            
            st.session_state["temp_gauge"].plotly_chart(
                create_temperature_bar(
                    current_temp,
                    df["temperature"].min(),
                    df["temperature"].max()
                ),
                use_container_width=True
            )

            # Update line charts with forecast for vibration
            st.session_state["vib_chart"].plotly_chart(
                create_line_chart(
                    df, 
                    "vibration", 
                    "Vibration", 
                    prediction_data=prediction_data
                ),
                use_container_width=True
            )

            st.session_state["press_chart"].plotly_chart(
                create_line_chart(df, "pressure", "Pressure"),
                use_container_width=True
            )

            st.session_state["power_chart"].plotly_chart(
                create_line_chart(df, "power", "Power Consumption"),
                use_container_width=True
            )

            # Compute metrics
            energy_consumption = (df["power"] * (1/3600)).sum()
            failure_probability = probability * 100 if probability is not None else 0.0

            # If we have a predicted failure, log it
            if prediction == 1:
                new_failure = {
                    "timestamp": df.index[-1].strftime("%Y-%m-%d %H:%M:%S"),
                    "Failure Probability": f"{failure_probability:.1f}%"
                }
                new_entry = pd.DataFrame([new_failure])
                if "failure_log" in st.session_state:
                    st.session_state.failure_log = pd.concat([st.session_state.failure_log, new_entry], ignore_index=True)
                    # Keep only the last 5
                    st.session_state.failure_log = st.session_state.failure_log.tail(5)

            # Update metrics
            with st.session_state["temp_container"]:
                cols = st.session_state["metrics"].columns(3)
                # Column 1: Temperature
                cols[0].metric(
                    "Temperature",
                    f"{current_temp:.1f}°C",
                    delta=f"{current_temp - df['temperature'].iloc[0]:.1f}°C" if len(df) > 1 else None,
                    delta_color="inverse"
                )
                
                # Column 2: Failure Probability
                failure_color = "normal"
                if failure_probability >= 75:
                    failure_color = "off"
                elif failure_probability >= 50:
                    failure_color = "inverse"
                    
                cols[1].metric(
                    "Failure Probability",
                    f"{failure_probability:.1f}%",
                    delta=None,
                    delta_color=failure_color
                )
                
                # Column 3: Energy Consumption
                cols[2].metric(
                    "Energy Consumption",
                    f"{energy_consumption:.2f} kWh"
                )
                
            # Display failure log if it exists and contains entries
            if "failure_log" in st.session_state and not st.session_state.failure_log.empty:
                st.session_state["failure_log_placeholder"].markdown(
                    """
                    <div class="failure-warning">
                        <h4>⚠️ Recent Potential Failure Detections</h4>
                        {table}
                    </div>
                    """.format(
                        table=st.session_state.failure_log.to_html(
                            index=False, 
                            classes="dataframe", 
                            border=0
                        )
                    ),
                    unsafe_allow_html=True
                )
            else:
                st.session_state["failure_log_placeholder"].empty()
                
    except Exception as e:
        print(f"Error updating dashboard: {e}")
        import traceback
        traceback.print_exc()

# Main loop
if __name__ == "__main__":
    while True:
        update_dashboard()
        time.sleep(0.1)  # Update 10 times per second for smoother animation