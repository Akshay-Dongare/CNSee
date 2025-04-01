import paho.mqtt.client as mqtt
import argparse
import pandas as pd
import json
import re
import threading

# Macros for QOS
QOS = 2
RETAIN = False
CLIENT_ID = "DataReceiver"
CLEAN_SESSION = False

# Topics
STATUS_TOPIC = "Data/" + CLIENT_ID + "/"
DATA_TOPIC = "Data/DataStreamer/"

MQTT_FIELDS = ["Timestamp", "RawData"]

# Cache
MAX_CACHE = 10
cached_messages = []

df = pd.DataFrame(columns=MQTT_FIELDS)


def fix_and_parse_json(raw):
    try:
        raw = str(raw)

        # Remove outermost quotes if present
        if raw.startswith('"') and raw.endswith('"'):
            raw = raw[1:-1]

        # Replace "" with " (double-double quote to single)
        raw = raw.replace('""', '"')
        raw = re.sub(r'\\"([^"]+)\\"(?=\s*:)', r'"\1"', raw)
        raw = re.sub(r'"{1,2}([^":]+)"{1,2}(?=\s*:)', r'"\1"', raw)

        # Try parsing
        return json.loads(raw)

    except json.JSONDecodeError as e:
        print("JSON error:", e)
        print("Offending raw data:", raw[:300])
        return {}
    except Exception as e:
        print("Unexpected error:", e)
        return {}


def parse_message(json_message):
    global df
    timestamp = json_message[MQTT_FIELDS[0]]
    data = json_message[MQTT_FIELDS[1]]
    print(timestamp + ": " + data)
    temp_df = pd.DataFrame({MQTT_FIELDS[0]: [timestamp], MQTT_FIELDS[1]: data})
    expanded_temp_df = pd.json_normalize(temp_df)  # Check this works
    pd.concat([df, expanded_temp_df], ignore_index=True)


def on_connect(client, userdata, flags, reason_code, properties):
    client.publish(STATUS_TOPIC, "online", qos=QOS, retain=RETAIN)
    client.subscribe(DATA_TOPIC, qos=QOS)


def on_disconnect(client, suerdata, flags, reason_code, properties):
    client.publish(STATUS_TOPIC, "offline", qos=QOS, retain=RETAIN)


def on_message(client, userdata, msg):
    global cached_messages

    if msg.topic == DATA_TOPIC:
        # print(msg.payload)
        message = msg.payload.decode()
        # print(message)
        try:
            json_message = json.loads(message)
            thread = threading.Thread(target=parse_message, args=(json_message,))
            thread.start()

        except Exception:
            # print(data)
            pass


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
    client.connect(args.broker_ip)

    # Start the MQTT Client
    client.loop_forever()


except KeyboardInterrupt:
    pass

finally:
    pass
