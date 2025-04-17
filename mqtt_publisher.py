import paho.mqtt.client as mqtt
import json
import time
import random
import pandas as pd

# MQTT Configuration
MQTT_BROKER = "localhost"
MQTT_PORT = 1883
MQTT_TOPIC = "machine/data"
VOLTAGE = 220  # Assumed constant voltage for power calculation

# Load the dataset to get value ranges
df = pd.read_csv('data/Predictive_Maintenance_v2_QAS1.csv')

# Convert timestamp column to datetime if it's not already
df['timestamp'] = pd.to_datetime(df['timestamp'])

# Get data ranges
temp_min, temp_max = df['temperature'].min(), df['temperature'].max()
vibration_min, vibration_max = df['vibration'].min(), df['vibration'].max()
pressure_min, pressure_max = df['pressure'].min(), df['pressure'].max()
current_min, current_max = df['motor_current'].min(), df['motor_current'].max()

# Initialize MQTT Client with protocol version 5
client = mqtt.Client(protocol=mqtt.MQTTv5)

try:
    print("Connecting to MQTT broker...")
    client.connect(MQTT_BROKER, MQTT_PORT, 60)
    client.loop_start()
    print("Connected successfully!")

    # Get initial values from the first row of the dataset
    current_row = 0
    total_rows = len(df)

    print("Starting to publish data...")
    while True:
        # Get the current row's data
        row = df.iloc[current_row]
        
        message = {
            'timestamp': row['timestamp'].isoformat(),
            'temperature': row['temperature'],
            'vibration': row['vibration'],
            'pressure': row['pressure'],
            'motor_current': row['motor_current'],
            'power': row['motor_current'] * VOLTAGE,
            'failure': row['failure']
        }

        print(f"Publishing: {message}")
        client.publish(MQTT_TOPIC, json.dumps(message))
        
        # Move to next row, wrap around if at the end
        current_row = (current_row + 1) % total_rows
        time.sleep(1)

except KeyboardInterrupt:
    print("\nStopping publisher...")
    client.loop_stop()
    client.disconnect()
    print("Publisher stopped.")
except Exception as e:
    print(f"Error: {e}")
    client.loop_stop()
    client.disconnect()