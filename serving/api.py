#!/usr/bin/env python3
"""
serving/api.py — FastAPI service exposing the model as a REST API + LangChain tool endpoint.

Run:        venv/bin/uvicorn test.api:app --host 0.0.0.0 --port 8001 --reload
            (or: venv/bin/python serving/api.py)
Health:     GET  http://localhost:8001/health
Predict:    POST http://localhost:8001/predict  {"text": "...", "model": "moe", "stylometrics": true}
Batch:      POST http://localhost:8001/predict/batch  {"texts": [...], "model": "moe"}
Models:     "moe" (default, length-gated Mixture-of-Experts, same as the live Vercel API),
            "lr" / "svm" (original single-model baselines)
Info:       GET  http://localhost:8001/model/info
Docs:       http://localhost:8001/docs  (Swagger UI)

cURL example:
  curl -X POST http://localhost:8001/predict -H "Content-Type: application/json" \
    -d '{"text": "In todays rapidly evolving digital landscape..."}'
"""
import sys
from pathlib import Path
from typing import List, Optional
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from inference import load_artifacts, predict_text, predict_batch
from moe.predict_moe import predict as moe_predict

MODELS = ("moe", "lr", "svm")

app = FastAPI(
    title="Human vs AI Text Classifier — API",
    description="Length-gated Mixture-of-Experts (default) plus the dual TF-IDF + LR/SVM baselines",
    version="2.0.0",
)
_ART = None
def art():
    global _ART
    if _ART is None:
        _ART = load_artifacts()
    return _ART

class PredictRequest(BaseModel):
    text: str = Field(..., description="Passage to classify")
    model: str = Field("moe", description="'moe' (default), 'lr' or 'svm'")
    stylometrics: bool = Field(False, description="Include stylometrics")

class PredictResponse(BaseModel):
    predicted_label: str
    probability_ai: float
    probability_human: float
    confidence: float
    model_used: str
    stylometrics: Optional[dict] = None
    # MoE-only fields (None for the lr/svm baselines)
    expert: Optional[str] = None
    words: Optional[int] = None
    threshold_used: Optional[float] = None
    text_type: Optional[str] = None
    type_confidence: Optional[float] = None
    warning: Optional[str] = None

class BatchRequest(BaseModel):
    texts: List[str]
    model: str = "moe"


def _check_model(model: str) -> str:
    m = model.lower()
    if m not in MODELS:
        raise HTTPException(status_code=422, detail=f"model must be one of {list(MODELS)}")
    return m

@app.get("/health")
def health():
    return {"status": "ok", "models_loaded": True}

@app.get("/model/info")
def model_info():
    a = art()
    return {
        "word_features": len(a["word_vec"].vocabulary_),
        "char_features": len(a["char_vec"].vocabulary_),
        "total_features": len(a["word_vec"].vocabulary_) + len(a["char_vec"].vocabulary_),
        "default_model": "moe",
        "models": {
            "moe": "Length-gated MoE: short (<=150w) / long (151-400w) / verylong (>400w) experts, "
                   "each word+char TF-IDF + LR, with type gate and length-adaptive thresholds",
            "lr": "Logistic Regression (C=1.5)",
            "svm": "Linear SVM Calibrated (C=1.0)",
        },
        "test_metrics_5k": {"lr": {"acc": 0.9926, "f1": 0.9900, "auc": 0.9994}, "svm": {"acc": 0.9958, "f1": 0.9943, "auc": 0.9995}},
    }

@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    model = _check_model(req.model)
    if model == "moe":
        r = moe_predict(req.text)
        stylo = predict_text(req.text, art(), model="lr", show_stylometrics=True).get("stylometrics") if req.stylometrics else None
        return PredictResponse(
            predicted_label=r["label"],
            probability_ai=r["prob_ai"],
            probability_human=r["prob_human"],
            confidence=r["confidence"],
            model_used=f"MoE ({r['expert']} expert)",
            stylometrics=stylo,
            expert=r["expert"],
            words=r["words"],
            threshold_used=r["threshold_used"],
            text_type=r["text_type"],
            type_confidence=r["type_confidence"],
            warning=r["warning"] or None,
        )
    r = predict_text(req.text, art(), model=model, show_stylometrics=req.stylometrics)
    return PredictResponse(
        predicted_label=r["predicted_label"],
        probability_ai=r["probability_ai"],
        probability_human=r["probability_human"],
        confidence=r["confidence"],
        model_used=r["model"],
        stylometrics=r.get("stylometrics"),
    )

@app.post("/predict/batch")
def predict_batch_endpoint(req: BatchRequest):
    model = _check_model(req.model)
    if model == "moe":
        out = []
        for t in req.texts:
            r = moe_predict(t)
            out.append({"predicted_label": r["label"], "probability_ai": r["prob_ai"],
                        "expert": r["expert"], "threshold_used": r["threshold_used"]})
        return out
    probs = predict_batch(req.texts, art(), model=model)
    return [{"predicted_label": "AI-Generated" if float(p)>=0.5 else "Human-Written", "probability_ai": float(p)} for p in probs]

@app.post("/langchain/tool")
def langchain_tool_endpoint(req: PredictRequest):
    """Same as /predict but shaped for LangChain agents (name/description for tool calling)."""
    from langchain_tool import ai_human_classifier
    out = ai_human_classifier.run({"text": req.text, "model": _check_model(req.model), "stylometrics": req.stylometrics})
    return {"tool": ai_human_classifier.name, "result": out}

if __name__ == "__main__":
    import uvicorn
    print("Starting API on http://localhost:8001  (Swagger: http://localhost:8001/docs)")
    uvicorn.run(app, host="0.0.0.0", port=8001)
