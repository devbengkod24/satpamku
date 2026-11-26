# Gunakan base image resmi PyTorch dengan dukungan CUDA 12.4
FROM pytorch/pytorch:2.4.0-cuda12.4-cudnn9-runtime

# Hindari prompt interaktif selama apt-get
ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1

# Install dependency sistem untuk OpenCV dan video streaming
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    ffmpeg \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Salin dependencies terlebih dahulu untuk memanfaatkan Docker layer caching
COPY requirements-satpamku.txt .

RUN pip install --no-cache-dir -r requirements-satpamku.txt

# Salin seluruh kode proyek
COPY . .

# Buat direktori penyimpanan event
RUN mkdir -p events/pending events/verified

# Expose port untuk Web App (7860) dan Label App (7862)
EXPOSE 7860 7862

# Default command: Menjalankan Web App
CMD ["python", "src/web_app.py", "--host", "0.0.0.0", "--port", "7860"]
