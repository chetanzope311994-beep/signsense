FROM python:3.12-slim
WORKDIR /srv
COPY requirements.txt .
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -r requirements.txt
COPY signsense ./signsense
COPY models ./models
COPY reports ./reports
RUN useradd --create-home signs
USER signs
EXPOSE 8000
CMD ["uvicorn", "signsense.app:app", "--host", "0.0.0.0", "--port", "8000"]
