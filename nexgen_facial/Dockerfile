FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
RUN chmod +x deployment/start_api.sh deployment/start_worker.sh
EXPOSE 8080
CMD ["bash", "deployment/start_api.sh"]
