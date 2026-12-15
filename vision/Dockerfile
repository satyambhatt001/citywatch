FROM python:3.11-slim
WORKDIR /vision
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 && rm -rf /var/lib/apt/lists/*
COPY requirements.txt .
RUN pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu torch torchvision && pip install --no-cache-dir -r requirements.txt
COPY crowd_monitor.py .
RUN python -c "from ultralytics import YOLO; YOLO('yolov8n.pt')"
ENTRYPOINT ["python", "crowd_monitor.py"]
