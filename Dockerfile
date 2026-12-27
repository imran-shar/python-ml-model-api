# ML Model API - Day 39. Stdlib only, so the image needs no pip install:
# the code and the trained model.json are the whole deployment.
FROM python:3.12-slim

# Never run the API as root inside the container.
RUN useradd --create-home appuser
WORKDIR /app

COPY model_api.py model.json ./

USER appuser
EXPOSE 8000

# The slim image has no curl/wget, so the healthcheck uses Python itself.
HEALTHCHECK --interval=30s --timeout=3s --retries=3 \
    CMD python3 -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=2)"

CMD ["python3", "model_api.py", "--serve", "--host", "0.0.0.0", "--port", "8000"]
