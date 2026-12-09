FROM python:3.13-slim

WORKDIR /app
COPY . /app

RUN pip install --no-cache-dir pillow tensorflow "opencv-python-headless>=4.10,<5.0"

EXPOSE 8765
CMD ["python", "app.py", "--host", "0.0.0.0", "--port", "8765", "--no-browser"]
