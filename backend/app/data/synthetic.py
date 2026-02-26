"""
Synthetic SME data generator for demo/training purposes.
Generates realistic SME financial records.
"""

import numpy as np
import pandas as pd
import uuid
from datetime import datetime, timedelta
import random

COMPANY_PREFIXES = [
    "Apex", "Zenith", "Nova", "Vanguard", "Pinnacle", "Summit", "Stellar",
    "Phoenix", "Titan", "Eclipse", "Meridian", "Horizon", "Vertex", "Prism",
    "Nexus", "Quantum", "Orbit", "Pulse", "Helix", "Catalyst", "Synergy",
    "Fusion", "Dynamo", "Venture", "Ascend", "Elevate", "Radiant", "Spectrum",
    "Infinity", "Momentum", "Crest", "Atlas", "Beacon", "Forge", "Spark"
]

COMPANY_SUFFIXES = [
    "Industries", "Solutions", "Technologies", "Enterprises", "Trading",
    "Manufacturing", "Exports", "Logistics", "Services", "Infra",
    "Agro", "Textiles", "Chemicals", "Metals", "Pharma", "Foods",
    "Electronics", "Auto Parts", "Packaging", "Plastics"
]

SECTORS = [
    "Manufacturing", "Trading", "Services", "Agriculture", "Textiles",
    "Chemicals", "Pharmaceuticals", "Food Processing", "Electronics",
    "Automotive", "Logistics", "Construction", "Packaging", "Metals"
]

SECTOR_RISK_MULTIPLIERS = {
    "Manufacturing": 1.1, "Trading": 1.0, "Services": 0.9, "Agriculture": 1.2,
    "Textiles": 1.15, "Chemicals": 1.05, "Pharmaceuticals": 0.85, "Food Processing": 0.95,
    "Electronics": 1.1, "Automotive": 1.2, "Logistics": 1.0, "Construction": 1.3,
    "Packaging": 0.9, "Metals": 1.25
}

CITIES = [
    "Mumbai", "Delhi", "Bangalore", "Hyderabad", "Chennai", "Pune",
    "Ahmedabad", "Kolkata", "Jaipur", "Lucknow", "Surat", "Nagpur",
    "Indore", "Coimbatore", "Vadodara"
]


def generate_company_name():
    num = random.randint(100, 9999)
    return f"{random.choice(COMPANY_PREFIXES)} {random.choice(COMPANY_SUFFIXES)} {num}"


def generate_sme_records(n=5000, seed=42):
    """Generate n synthetic SME records with realistic financial features."""
    np.random.seed(seed)
    random.seed(seed)

    records = []
    used_names = set()

    for _ in range(n):
        # Generate unique company name
        name = generate_company_name()
        while name in used_names:
            name = generate_company_name()
        used_names.add(name)

        sme_id = str(uuid.uuid4())[:8].upper()

        # Core financial features
        # Skewed revenue
        annual_revenue = np.random.lognormal(mean=14, sigma=1.5) 
        annual_revenue = round(min(max(annual_revenue, 100000), 500000000), 0)

        # Log-normal debt-to-equity
        debt_to_equity = round(np.random.lognormal(mean=0.2, sigma=0.6), 2)
        current_ratio = round(np.random.lognormal(mean=0.3, sigma=0.5), 2)
        current_ratio = min(max(current_ratio, 0.1), 6.0)

        interest_coverage = round(np.random.gamma(4, 1), 2)
        interest_coverage = min(max(interest_coverage, 0.1), 15.0)

        years_in_business = int(np.random.gamma(3, 4))
        years_in_business = min(max(years_in_business, 1), 40)

        cash_flow_ratio = round(np.random.normal(0.15, 0.12), 3)
        cash_flow_ratio = min(max(cash_flow_ratio, -0.3), 0.5)

        profit_margin = round(np.random.normal(0.08, 0.10), 3)
        profit_margin = min(max(profit_margin, -0.25), 0.40)

        loan_amount = round(annual_revenue * np.random.uniform(0.1, 0.6), 0)
        loan_tenure_months = random.choice([12, 18, 24, 36, 48, 60])

        gst_compliance_score = round(np.random.beta(6, 2) * 100, 1)
        trade_references = int(np.random.poisson(5))
        trade_references = min(max(trade_references, 0), 20)

        banking_relationship_years = min(years_in_business, int(np.random.gamma(2, 2)))
        banking_relationship_years = max(banking_relationship_years, 0)

        past_defaults = 1 if np.random.random() < 0.10 else 0
        collateral_coverage = round(np.random.uniform(0.5, 2.5), 2)

        sector = random.choice(SECTORS)
        city = random.choice(CITIES)

        sector_risk = SECTOR_RISK_MULTIPLIERS.get(sector, 1.0)

        # Realistic default probability formulation ensuring strong correlation
        risk_score = (
            0.20 * min(debt_to_equity / 4, 1.0)
            + 0.15 * max(1 - current_ratio / 1.5, 0)
            + 0.15 * max(1 - interest_coverage / 2, 0)
            + 0.10 * max(1 - years_in_business / 10, 0)
            + 0.15 * (max(-cash_flow_ratio / 0.1, 0) if cash_flow_ratio < 0 else 0)
            + 0.10 * (max(-profit_margin / 0.1, 0) if profit_margin < 0 else 0)
            + 0.15 * past_defaults
            + 0.05 * max(1 - collateral_coverage, 0)
        ) * sector_risk
        
        risk_score += np.random.normal(0, 0.02) # Add noise
        default_probability = round(min(max(risk_score, 0.01), 0.95), 4)

        # Target 10-20% default rate clearly separable
        if default_probability > 0.45:
            is_default = 1 if np.random.random() < 0.95 else 0
        elif default_probability > 0.30:
            is_default = 1 if np.random.random() < 0.50 else 0
        else:
            is_default = 1 if np.random.random() < 0.02 else 0

        # Generate some historical trend data points
        base_risk = default_probability
        trend = []
        for m in range(6):
            point = base_risk + np.random.normal(0, 0.02) + (m * np.random.normal(0, 0.005))
            trend.append(round(min(max(point, 0.01), 0.95), 4))

        # Determine risk category
        if default_probability < 0.30:
            risk_category = "Low"
        elif default_probability < 0.50:
            risk_category = "Medium"
        else:
            risk_category = "High"

        # Last evaluation date
        days_ago = random.randint(0, 30)
        last_evaluated = (datetime.now() - timedelta(days=days_ago)).isoformat()

        record = {
            "id": sme_id,
            "company_name": name,
            "sector": sector,
            "city": city,
            "annual_revenue": annual_revenue,
            "debt_to_equity": debt_to_equity,
            "current_ratio": current_ratio,
            "interest_coverage": interest_coverage,
            "years_in_business": years_in_business,
            "cash_flow_ratio": cash_flow_ratio,
            "profit_margin": profit_margin,
            "loan_amount": loan_amount,
            "loan_tenure_months": loan_tenure_months,
            "gst_compliance_score": gst_compliance_score,
            "trade_references": trade_references,
            "banking_relationship_years": banking_relationship_years,
            "past_defaults": past_defaults,
            "collateral_coverage": collateral_coverage,
            "default_probability": default_probability,
            "risk_category": risk_category,
            "is_default": is_default,
            "risk_trend": trend,
            "last_evaluated": last_evaluated,
        }
        records.append(record)

    return records


def get_feature_columns():
    """Return the list of feature columns used for ML training."""
    return [
        "annual_revenue", "debt_to_equity", "current_ratio",
        "interest_coverage", "years_in_business", "cash_flow_ratio",
        "profit_margin", "loan_amount", "loan_tenure_months",
        "gst_compliance_score", "trade_references",
        "banking_relationship_years", "past_defaults", "collateral_coverage"
    ]


def get_dataframe(records=None):
    """Convert records to a pandas DataFrame."""
    if records is None:
        records = generate_sme_records()
    return pd.DataFrame(records)


# In-memory store
_sme_database = None


def get_sme_database():
    """Get or initialize the in-memory SME database."""
    global _sme_database
    if _sme_database is None:
        # Generate 100 for the active UI portfolio so it's not too heavy, models use 5000+
        _sme_database = generate_sme_records(n=100)
    return _sme_database


def add_sme_record(record):
    """Add a new SME record to the database."""
    db = get_sme_database()
    db.append(record)
    return record


def get_sme_by_id(sme_id):
    """Get a single SME by ID."""
    db = get_sme_database()
    for sme in db:
        if sme["id"] == sme_id:
            return sme
    return None
