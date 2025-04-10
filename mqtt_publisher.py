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
df = pd.read_csv('Predictive_Maintenance_v2.csv')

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

    current_temp = (temp_min + temp_max) / 2
    current_vibration = (vibration_min + vibration_max) / 2
    current_pressure = (pressure_min + pressure_max) / 2
    current_motor = (current_min + current_max) / 2

    print("Starting to publish data...")
    while True:
        current_temp += random.uniform(-0.5, 0.5)
        current_temp = max(temp_min, min(temp_max, current_temp))

        current_vibration += random.uniform(-0.05, 0.05)
        current_vibration = max(vibration_min, min(vibration_max, current_vibration))

        current_pressure += random.uniform(-2, 2)
        current_pressure = max(pressure_min, min(pressure_max, current_pressure))

        current_motor += random.uniform(-0.3, 0.3)
        current_motor = max(current_min, min(current_max, current_motor))

        failure = 1 if random.random() < 0.01 else 0

        if failure:
            current_temp *= 1.2
            current_vibration *= 1.5
            current_pressure *= 0.7
            current_motor *= 1.3

        power = current_motor * VOLTAGE

        message = {
            'temperature': current_temp,
            'vibration': current_vibration,
            'pressure': current_pressure,
            'motor_current': current_motor,
            'power': power,
            'failure': failure
        }

        print(f"Publishing: {message}")
        client.publish(MQTT_TOPIC, json.dumps(message))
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