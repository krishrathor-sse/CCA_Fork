FROM public.ecr.aws/docker/library/python:3.12-slim

# Set working directory in container
WORKDIR /app

# Install Poppler utils and other dependencies
RUN apt-get update && apt-get install -y \
    poppler-utils \
    libglib2.0-0 \
    libsm6 \
    libxrender1 \
    libxext6 \
    && rm -rf /var/lib/apt/lists/*

# Copy everything into the container
COPY . .

# Install Python dependencies and clean up
RUN pip install --no-cache-dir -r requirements.txt \
    && rm -rf /root/.cache/pip \
    && find /app -type d -name '__pycache__' -exec rm -rf {} +

# Expose port
EXPOSE 9050

# Change working directory to scripts/Gemini
WORKDIR /app/scripts

# Run FastAPI with main:app
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "9055"]