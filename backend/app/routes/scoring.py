"""
Scoring API routes — predict default probability and SHAP explainability.
"""

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from typing import Optional

from app.models.ml_model import predict_default, get_shap_explanation, get_metrics
from app.data.synthetic import get_feature_columns
import time

router = APIRouter(prefix="/api", tags=["scoring"])


class ScoringRequest(BaseModel):
    annual_revenue: float
    debt_to_equity: float
    current_ratio: float
    interest_coverage: float
    years_in_business: int
    cash_flow_ratio: float
    profit_margin: float
    loan_amount: float
    loan_tenure_months: int
    gst_compliance_score: float
    trade_references: int
    banking_relationship_years: int
    past_defaults: int
    collateral_coverage: float


class ScoringResponse(BaseModel):
    default_probability: float
    risk_category: str


class ExplainResponse(BaseModel):
    contributions: list
    base_value: float


@router.post("/score", response_model=ScoringResponse)
async def score_sme(request: ScoringRequest):
    """Score an SME and return default probability + risk category."""
    try:
        features = request.model_dump()
        result = predict_default(features)
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Scoring error: {str(e)}")


@router.post("/explain", response_model=ExplainResponse)
async def explain_score(request: ScoringRequest):
    """Get SHAP-based explainability for an SME score."""
    try:
        features = request.model_dump()
        result = get_shap_explanation(features)
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Explainability error: {str(e)}")


class PredictResponse(BaseModel):
    default_probability: float
    risk_band: str
    shap_values: list
    confidence_score: float
    response_time_ms: float

@router.post("/predict", response_model=PredictResponse, summary="Predict SME Default Risk with Explainability")
async def predict_full(request: ScoringRequest):
    """
    Enterprise Endpoint: Returns default probability, risk band, SHAP values, and confidence score in a single unified call.
    """
    start_time = time.time()
    try:
        features = request.model_dump()
        score_res = predict_default(features)
        explain_res = get_shap_explanation(features)
        metrics = get_metrics()
        
        threshold = metrics.get('optimal_threshold', 0.5)
        prob = score_res["default_probability"]
        
        # Calculate a confidence score based on distance from the decision boundary
        max_dist = max(threshold, 1.0 - threshold)
        confidence = min(round((abs(prob - threshold) / max_dist) * 100, 1), 100.0)
        
        latency = round((time.time() - start_time) * 1000, 2)
        print(f"[API] POST /predict | Latency: {latency}ms | PD: {prob} | Confidence: {confidence}%")

        return {
            "default_probability": prob,
            "risk_band": score_res["risk_category"],
            "shap_values": explain_res["contributions"],
            "confidence_score": confidence,
            "response_time_ms": latency
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction error: {str(e)}")


@router.get("/model/metrics")
async def model_metrics():
    """Get model performance metrics (ROC-AUC, accuracy, etc.)."""
    try:
        metrics = get_metrics()
        return metrics
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Metrics error: {str(e)}")


@router.get("/model/features")
async def model_features():
    """Get the list of features used by the model."""
    return {"features": get_feature_columns()}
