# ==========================
# CPU için Hafif Python 3.11 + Debian Bookworm
# ==========================
FROM python:3.11-slim-bookworm

# Çalışma dizinini belirle
WORKDIR /app

# ==========================
# Gerekli Sistem Kütüphaneleri
# ==========================
RUN apt-get update && apt-get install -y \
    libgl1 libglib2.0-0 libsm6 libxext6 libxrender-dev \
    && rm -rf /var/lib/apt/lists/*

# ==========================
# Python Bağımlılıklarını Yükle
# ==========================

COPY docker/requirements.txt /app/
RUN pip install --no-cache-dir -r /app/requirements.txt

# ==========================
# Proje Dosyalarını Kopyala
# ==========================
COPY . /app/
WORKDIR /app/src/

# ==========================
# Varsayılan Komut
# ==========================
CMD ["python", "main.py"]
