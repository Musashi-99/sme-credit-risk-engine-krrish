"""
Portfolio API routes — CRUD operations for SME portfolio management.
"""

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from typing import Optional, List
import uuid
from datetime import datetime

from app.data.synthetic import get_sme_database, add_sme_record, get_sme_by_id
from app.models.ml_model import predict_default

router = APIRouter(prefix="/api", tags=["portfolio"])


class SmeCreateRequest(BaseModel):
    company_name: str
    sector: str
    city: str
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


@router.get("/portfolio")
async def get_portfolio():
    """Get all SMEs in the portfolio with risk scores."""
    db = get_sme_database()
    LGD = 0.45
    portfolio = []
    for sme in db:
        expected_loss = round(sme["default_probability"] * LGD * sme["loan_amount"], 2)
        portfolio.append({
            "id": sme["id"],
            "company_name": sme["company_name"],
            "sector": sme["sector"],
            "city": sme["city"],
            "annual_revenue": sme["annual_revenue"],
            "loan_amount": sme["loan_amount"],
            "expected_loss": expected_loss,
            "default_probability": sme["default_probability"],
            "risk_category": sme["risk_category"],
            "risk_trend": sme.get("risk_trend", []),
            "last_evaluated": sme.get("last_evaluated", ""),
        })
    return portfolio


@router.get("/portfolio/summary")
async def get_portfolio_summary():
    """Get portfolio-level summary statistics."""
    db = get_sme_database()
    total = len(db)
    probs = [s["default_probability"] for s in db]
    categories = [s["risk_category"] for s in db]

    LGD = 0.45
    total_expected_loss = 0
    sector_breakdown = {}

    for s in db:
        el = s["default_probability"] * LGD * s["loan_amount"]
        total_expected_loss += el
        sector = s["sector"]
        if sector not in sector_breakdown:
            sector_breakdown[sector] = {"count": 0, "expected_loss": 0, "exposure": 0}
        sector_breakdown[sector]["count"] += 1
        sector_breakdown[sector]["expected_loss"] += el
        sector_breakdown[sector]["exposure"] += s["loan_amount"]

    return {
        "total_smes": total,
        "avg_default_probability": round(sum(probs) / total, 4) if total > 0 else 0,
        "high_risk_count": categories.count("High"),
        "medium_risk_count": categories.count("Medium"),
        "low_risk_count": categories.count("Low"),
        "max_default_probability": round(max(probs), 4) if probs else 0,
        "min_default_probability": round(min(probs), 4) if probs else 0,
        "total_loan_exposure": sum(s["loan_amount"] for s in db),
        "total_expected_loss": round(total_expected_loss, 2),
        "sector_breakdown": sector_breakdown,
    }


@router.get("/sme/{sme_id}")
async def get_sme_detail(sme_id: str):
    """Get detailed info for a single SME."""
    sme = get_sme_by_id(sme_id)
    if sme is None:
        raise HTTPException(status_code=404, detail="SME not found")
    return sme


@router.post("/sme")
async def create_sme(request: SmeCreateRequest):
    """Add a new SME to the portfolio and score it."""
    features = {
        "annual_revenue": request.annual_revenue,
        "debt_to_equity": request.debt_to_equity,
        "current_ratio": request.current_ratio,
        "interest_coverage": request.interest_coverage,
        "years_in_business": request.years_in_business,
        "cash_flow_ratio": request.cash_flow_ratio,
        "profit_margin": request.profit_margin,
        "loan_amount": request.loan_amount,
        "loan_tenure_months": request.loan_tenure_months,
        "gst_compliance_score": request.gst_compliance_score,
        "trade_references": request.trade_references,
        "banking_relationship_years": request.banking_relationship_years,
        "past_defaults": request.past_defaults,
        "collateral_coverage": request.collateral_coverage,
    }

    # Score the new SME
    score_result = predict_default(features)

    record = {
        "id": str(uuid.uuid4())[:8].upper(),
        **request.model_dump(),
        "default_probability": score_result["default_probability"],
        "risk_category": score_result["risk_category"],
        "is_default": 0,
        "risk_trend": [score_result["default_probability"]],
        "last_evaluated": datetime.now().isoformat(),
    }

    add_sme_record(record)
    return record
