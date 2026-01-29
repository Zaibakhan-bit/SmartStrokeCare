import win32com.client
speaker = win32com.client.Dispatch("SAPI.SpVoice")

for line in ["Testing first line", "Testing second line", "Testing third line"]:
    print(line)
    speaker.Speak(line)
