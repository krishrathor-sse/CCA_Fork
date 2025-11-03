#!/bin/bash
cd /home/ubuntu/lock_right

# Kill any process using port 8045
PORT=8045
PID=$(lsof -ti :$PORT)
if [ -n "$PID" ]; then
    echo "Killing process on port $PORT (PID: $PID)"
    kill -9 $PID
fi

# Activate venv
source venv/bin/activate

# Start app in background with logging
#nohup python main.py > app.log 2>&1 &
nohup uvicorn app.main:app --reload --port 8045 > app.log 2>&1 &
echo "App started on port $PORT"