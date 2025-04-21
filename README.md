# Running CNSee
## 1. Set up a mosquitto broker
Go to https://mosquitto.org/ and download the 64 bit installer for Windows, then run it while following the installer instructions.

## 2. Run the mosquitto broker from the folder location C:\Program Files\mosquitto
```
mosquitto
```

## 3. On another machine on the same network (preferrably a mobile hotspot) create a python virtual environment
```
python3 -m venv
source venv/bin/activate
```

## 4. After creating and activating the python virtual environment, install the requirements
```
pip install -r requirements.txt
```

## 5. Determine the IP Address of the machine running the mosquitto broker

## 6. Run CNSee.py
```
streamlist run CNSee.py <BROKER_IP>
```

## 7. Run Data Streamer
```
python mqtt/data_streamer.py <BROKER_IP> <CSV_FILE>
```