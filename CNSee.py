import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import paho.mqtt.client as mqtt
import json
import queue
import threading
from datetime import datetime
import time
import joblib
import argparse

# Macros for QOS
QOS = 2
RETAIN = False
CLIENT_ID = "DataReceiver"
CLEAN_SESSION = False

# Topics
STATUS_TOPIC = "Data/" + CLIENT_ID + "/"
DATA_TOPIC = "Data/DataStreamer/"

CSV_HEADERS = ['timestamp', 'temperature', 'vibration', 'pressure',
               'motor_current', 'power', 'failure']

WINDOW_SIZE = 60  # 60 minutes
SLIDE_STEP = 5    # 5 minutes

# Temperature thresholds for color changes
TEMP_THRESHOLDS = {
    "normal": 60,  # Below this is normal (green)
    "warning": 80  # Below this is warning (yellow)
    # Above warning is danger (red)
}

power_df = pd.DataFrame({'power': []})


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


def on_connect(client, userdata, flags, reason_code, properties):
    client.publish(STATUS_TOPIC, "online", qos=QOS, retain=RETAIN)
    client.subscribe(DATA_TOPIC, qos=QOS)


def on_disconnect(client, suerdata, flags, reason_code, properties):
    client.publish(STATUS_TOPIC, "offline", qos=QOS, retain=RETAIN)


def on_message(client, userdata, msg):
    if msg.topic == DATA_TOPIC:
        message = msg.payload.decode()
        try:
            data = json.loads(message)
            data_queue.put(data)

        except Exception:
            pass


def start_mqtt_client(broker):
    client.connect(broker)

    # Start the MQTT Client
    client.loop_forever()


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
            'y': 0.85,
            'x': 0.5,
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


def create_line_chart(df, y_col, title, height=300):
    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=df['timestamp'],
        y=df[y_col],
        mode='lines',
        name=y_col,
        line=dict(width=2)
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
            title=y_col
        )
    )

    return fig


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


def update_dashboard():
    global power_df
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
            new_power = pd.DataFrame([{'power': d['power']}])
            power_df = pd.concat([power_df, new_power], ignore_index=True)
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
            # Make prediction
            prediction, probability = predict_failure(df)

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
                create_line_chart(df, 'vibration', 'Vibration'),
                use_container_width=True
            )

            st.session_state['press_chart'].plotly_chart(
                create_line_chart(df, 'pressure', 'Pressure'),
                use_container_width=True
            )

            st.session_state['power_chart'].plotly_chart(
                create_line_chart(df, 'power', 'Power Consumption'),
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
    try:
        # Parse args
        parser = argparse.ArgumentParser(description="Data Receiver from Data Streamer")
        parser.add_argument('broker_ip', type=str, help="Broker IP Address")
        args = parser.parse_args()

        client = mqtt.Client(
            callback_api_version=mqtt.CallbackAPIVersion.VERSION2,
            client_id=CLIENT_ID,
            clean_session=CLEAN_SESSION,
        )

        client.on_connect = on_connect
        client.on_disconnect = on_disconnect
        client.on_message = on_message
        client.will_set("Status/DataReceiver/", "offline", qos=QOS, retain=RETAIN)

        mqtt_thread = threading.Thread(target=start_mqtt_client, args=(args.broker_ip,))
        mqtt_thread.start()

        # Initialize session state
        if 'data' not in st.session_state:
            st.session_state.data = pd.DataFrame(columns=['timestamp', 'temperature', 'vibration', 'pressure', 'motor_current', 'power', 'failure'])
            st.session_state.last_slide = datetime.now()
            st.session_state.model = load_model()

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

        while True:
            update_dashboard()
            time.sleep(0.1)  # Update 10 times per second for smoother animation

    except KeyboardInterrupt:
        pass

    finally:
        pass
