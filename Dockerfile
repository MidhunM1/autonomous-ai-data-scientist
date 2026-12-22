FROM python:3.13-slim
WORKDIR /app
ENV PUBLIC_DEMO=1
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY jobs.py providers.py cloud_auth.py cloud_store.py special.py dashboard.py demo.py questions.py evidence.py intake.py app.py engine.py report.py api.py ./
EXPOSE 8501
CMD ["streamlit","run","app.py","--server.address=0.0.0.0"]
