import subprocess
import sys
import time
import urllib.request
import os

os.system("for /f \"tokens=5\" %a in ('netstat -a -n -o ^| findstr :8000') do taskkill /f /pid %a >nul 2>&1")
time.sleep(1)

p = subprocess.Popen([sys.executable, "backend.py"])
time.sleep(4)

for i in range(5):
    try:
        with urllib.request.urlopen("http://localhost:8000/api/pairs") as response:
            print("Server started successfully! Response:", response.read().decode())
            break
    except Exception as e:
        print(f"Attempt {i+1}: waiting for server...", e)
        time.sleep(2)
else:
    print("Failed to connect to server.")
