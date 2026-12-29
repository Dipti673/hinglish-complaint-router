"""
FastAPI service serving the INT8-quantized ONNX Hinglish Complaint Router.
"""
from contextlib import asynccontextmanager
from pathlib import Path
import time

import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from transformers import AutoTokenizer

from src.preprocess import clean_hinglish_text

MODEL_DIR = Path("models/onnx/int8")
ONNX_PATH = MODEL_DIR / "model.onnx"

LABEL_TO_CLASS = {
    0: "positive_or_general",
    1: "negative_complaint",
}

ROUTING_QUEUE_MAP = {
    "positive_or_general": "standard_feedback_log",
    "negative_complaint": "priority_escalation_queue",
}

ml_artifacts = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    if not ONNX_PATH.exists():
        raise RuntimeError(
            f"ONNX model not found at {ONNX_PATH}. "
            "Unzip onnx_int8.zip into models/onnx/int8/ first."
        )
    ml_artifacts["tokenizer"] = AutoTokenizer.from_pretrained(MODEL_DIR)
    ml_artifacts["session"] = ort.InferenceSession(
        str(ONNX_PATH), providers=["CPUExecutionProvider"]
    )
    yield
    ml_artifacts.clear()


app = FastAPI(
    title="Hinglish Complaint Router API",
    description="Low-latency INT8 ONNX model for routing code-mixed Indian customer complaints.",
    version="1.0.0",
    lifespan=lifespan,
)


class ComplaintRequest(BaseModel):
    text: str = Field(
        ...,
        min_length=2,
        max_length=1000,
        examples=["Mera refund abhi tak nahi aaya bhai, order cancelled 5 days ago!"],
    )


class ComplaintResponse(BaseModel):
    cleaned_text: str
    predicted_class: str
    routing_queue: str
    confidence: float
    latency_ms: float


def _softmax(logits: np.ndarray) -> np.ndarray:
    exp_logits = np.exp(logits - np.max(logits, axis=-1, keepdims=True))
    return exp_logits / np.sum(exp_logits, axis=-1, keepdims=True)


@app.get("/health")
def health_check():
    return {
        "status": "ok",
        "model_loaded": "session" in ml_artifacts,
        "runtime": "onnxruntime_int8",
    }


@app.post("/predict", response_model=ComplaintResponse)
def predict_complaint(payload: ComplaintRequest):
    if "session" not in ml_artifacts or "tokenizer" not in ml_artifacts:
        raise HTTPException(status_code=503, detail="Model not loaded")

    start_time = time.perf_counter()

    cleaned = clean_hinglish_text(payload.text)
    if not cleaned:
        raise HTTPException(status_code=400, detail="Text is empty after cleaning")

    tokenizer = ml_artifacts["tokenizer"]
    session = ml_artifacts["session"]

    inputs = tokenizer(
        cleaned,
        return_tensors="np",
        truncation=True,
        max_length=128,
        padding=True,
    )

    ort_inputs = {
        "input_ids": inputs["input_ids"].astype(np.int64),
        "attention_mask": inputs["attention_mask"].astype(np.int64),
    }

    logits = session.run(["logits"], ort_inputs)[0]
    probs = _softmax(logits)[0]
    pred_id = int(np.argmax(probs))
    confidence = float(probs[pred_id])

    pred_class = LABEL_TO_CLASS.get(pred_id, "positive_or_general")
    routing_queue = ROUTING_QUEUE_MAP[pred_class]
    latency_ms = (time.perf_counter() - start_time) * 1000

    return ComplaintResponse(
        cleaned_text=cleaned,
        predicted_class=pred_class,
        routing_queue=routing_queue,
        confidence=round(confidence, 4),
        latency_ms=round(latency_ms, 2),
    )