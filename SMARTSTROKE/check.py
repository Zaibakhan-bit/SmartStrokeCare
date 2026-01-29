import serial
print(serial.__file__)  # should point to site-packages, NOT your project folder
arduino = serial.Serial('COM3', 9600)
print("Serial opened successfully")
