
import streamlit as st
import pandas as pd
import paho.mqtt.client as mqtt


st.set_page_config(page_title="MQTT + Data Visualizer", layout="wide")
st.title("Real-Time MQTT Data Visualizer")

# Sidebar input for MQTT config
with st.sidebar:
    st.header("MQTT Settings")
    broker = st.text_input("Broker URL", value="mqtt.eclipseprojects.io")
    port = st.number_input("Port", value=1883)
    topic = st.text_input("Topic", value="sensor/data")
    connect_btn = st.button("Connect")

# Shared state for storing latest data
if "mqtt_data" not in st.session_state:
    st.session_state.mqtt_data = "Waiting for data..."
if "connected" not in st.session_state:
    st.session_state.connected = False

# MQTT callbacks
def on_connect(client, userdata, flags, rc):
    print("Connected with result code", rc)
    client.subscribe(st.session_state.topic)

def on_message(client, userdata, msg):
    st.session_state.mqtt_data = msg.payload.decode()
    st.session_state.connected = True

# When Connect button is clicked
if connect_btn:
    st.session_state.broker = broker
    st.session_state.port = port
    st.session_state.topic = topic

    client = mqtt.Client()
    client.on_connect = on_connect
    client.on_message = on_message

    try:
        client.connect(broker, port, 60)
        client.loop_start()

        # Wait briefly for a message
        import time
        st.info("Connecting and waiting for message...")
        time.sleep(2)
        client.loop_stop()

        st.success("Message received!" if st.session_state.mqtt_data != "Waiting for data..." else "No data received.")
    except Exception as e:
        st.error(f"Connection failed: {e}")

# Show latest MQTT message
st.metric(label=" Latest MQTT Value", value=st.session_state.mqtt_data)

st.markdown("---")
st.header("Static Visualization from Machine Data")

# Load static CSV data
@st.cache_data
def load_data():
    df = pd.read_csv("3_25_expanded.csv")
    df['Timestamp'] = pd.to_datetime(df['Timestamp'], errors='coerce')
    return df

df = load_data()
sample_df = df.head(500)

# Spindle RPM Line Chart
st.subheader("Spindle RPM Over Time")
st.line_chart(sample_df.set_index("Timestamp")["Spindle RPM (read only)"])

# Tool Changes Bar Chart
st.subheader("Tool Changes Distribution")
tool_change_counts = sample_df["Tool Changes (total)"].value_counts().sort_index()
st.bar_chart(tool_change_counts)

# Axis Load Comparison
st.subheader("Max Axis Load Comparison")
axis_loads = sample_df[["Max axis load for X", "Max axis load for Y", "Max axis load for Z"]]
st.line_chart(axis_loads)

# Summary Metrics
st.subheader("Summary Metrics")
col1, col2, col3 = st.columns(3)
col1.metric("Max Spindle RPM", f"{df['Spindle RPM (read only)'].max():,.0f}")
col2.metric("Total Tool Changes", f"{df['Tool Changes (total)'].sum():,}")
col3.metric("Max Vibration (Tool 10)", f"{df['Max recorded vibrations of tool 10'].max():.2f}")

st.caption("Showing static snapshot from uploaded CSV (first 500 rows).")
