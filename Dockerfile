# Dr. House prototype
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY backend ./backend
COPY frontend ./frontend
COPY data ./data
COPY tools ./tools
COPY mock_response.json ./
COPY README.md ./
COPY .streamlit/config.toml ./.streamlit/config.toml

EXPOSE 8000 8501
