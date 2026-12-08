FROM python:3.11-slim
WORKDIR /app
RUN apt-get update && apt-get install -y libgl1 libglib2.0-0 && rm -rf /var/lib/apt/lists/*
COPY requirements.txt .
RUN pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu
RUN pip install --no-cache-dir -r requirements.txt
COPY requirements-export.txt .
RUN pip install --no-cache-dir -r requirements-export.txt
COPY . .
RUN mkdir -p /app/uploads/original /app/uploads/processed
CMD ["uvicorn","app.main:app","--host","0.0.0.0","--port","8000","--reload"]
