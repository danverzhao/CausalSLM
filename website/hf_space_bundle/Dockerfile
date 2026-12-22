# Hugging Face Docker Space (Free 2 vCPU / 16 GB RAM tier)
# Runs FastAPI on port 7860 (the default port expected by HF Spaces).
FROM python:3.11-slim

WORKDIR /app

# Install CPU-only PyTorch wheel first for a much smaller, faster Docker build
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt

# Copy your model code, losses, app, and optional frontend/weights
COPY . /app

# Hugging Face Spaces runs containers as non-root user 1000
RUN useradd -m -u 1000 user && chown -R user:user /app
USER user
ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH \
    HF_HOME=/home/user/.cache/huggingface \
    TOKENIZERS_PARALLELISM=false

EXPOSE 7860

CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "7860"]
