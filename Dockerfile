FROM python:3.13-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt \
    && pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu

COPY . /app

EXPOSE 8765
CMD ["python", "app.py", "--host", "0.0.0.0", "--port", "8765", "--no-browser"]
