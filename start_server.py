import subprocess
import sys
import time
import urllib.request
import os

# Убиваем только процесс, который реально слушает порт 8000 (игнорируя PID 0)
os.system('for /f "tokens=5" %a in (\'netstat -a -n -o ^| findstr :8000 ^| findstr LISTENING\') do if not "%a"=="0" taskkill /f /pid %a >nul 2>&1')
time.sleep(1)

p = subprocess.Popen([sys.executable, "backend.py"])

for i in range(10):
    try:
        with urllib.request.urlopen("http://localhost:8000/api/pairs") as response:
            print("Server started successfully! Response:", response.read().decode("utf-8"))
            break
    except Exception:
        time.sleep(1)
else:
    print("Failed to connect to server.")
    p.terminate()
    sys.exit(1)

# Держим сервер запущенным до нажатия Ctrl+C
try:
    p.wait()
except KeyboardInterrupt:
    p.terminate()
