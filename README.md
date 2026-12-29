# Hinglish & Code-Mixed Complaint Router

An end-to-end, production-ready ML engineering pipeline that classifies and routes noisy **Hinglish / code-mixed Indian customer support complaints** using a fine-tuned multilingual Transformer quantized to **INT8 ONNX** for low-latency CPU serving.

## Why This Project?
Generic sentiment models and standard English pipelines struggle with real Indian customer support text filled with code-mixing, slang (`nhi`, `acnt`, `bcz`), stretched characters (`plzzzz`), and dropped punctuation. This project focuses on **MLOps and inference optimization**—decoupling PyTorch from production, shrinking the model footprint, and serving predictions through a containerized FastAPI microservice.

## Architecture & Pipeline
1. **Data Ingestion (`src/download_data.py`)**: Pulls `ai4bharat/IndicSentiment` (`translation-hi`, `validation+test`), deduplicates before splitting to prevent data leakage, and creates reproducible stratified `70/15/15` partitions (`train: 806`, `val: 173`, `test: 173`).
2. **Text Normalization (`src/preprocess.py`)**: Shared cleaner handling URLs, `@mentions`, stretched characters, and Hinglish slang across both training and inference to prevent train-serve skew.
3. **Baseline Model (`src/train_baseline.py`)**: `TF-IDF (1-2 grams) + Logistic Regression` with balanced class weights.
4. **Transformer Fine-Tuning & Quantization**: Fine-tuned `distilbert-base-multilingual-cased` on GPU, exported to ONNX, and dynamically quantized to **INT8** (`models/onnx/int8/model.onnx`).
5. **Serving (`src/api.py`)**: Lightweight FastAPI service running pure `onnxruntime` (no PyTorch dependency in production).
6. **Testing, Docker & CI**: Unit tests via `pytest`, slim `python:3.11-slim` Docker image, and automated GitHub Actions CI.

## Key Results & Benchmarks

| Metric | Value |
| :--- | :--- |
| **Baseline Macro-F1** (`TF-IDF + LogReg`) | `0.7959` |
| **Quantized Model Format** | ONNX INT8 (self-contained `model.onnx`) |
| **INT8 Model Size** | `129.9 MB` (~4× smaller than ~515 MB FP32 weights) |
| **Local CPU Inference Latency** | `74.26 ms` per request |

## Sample API Usage

**Request** (`POST /predict`):
```json
{
  "text": "Mera refund abhi tak nahi aaya bhai, order cancelled 5 days ago!"
}