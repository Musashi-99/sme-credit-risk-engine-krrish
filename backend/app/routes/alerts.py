"""
Early Warning Alerts API — persistent SQLite anomalies.
"""

from fastapi import APIRouter
from datetime import datetime
import sqlite3
import os

from app.data.synthetic import get_sme_database

router = APIRouter(prefix="/api", tags=["alerts"])

DB_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "alerts.db")

def init_db():
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute('''
        CREATE TABLE IF NOT EXISTS alerts (
            id TEXT PRIMARY KEY,
            sme_id TEXT,
            company_name TEXT,
            sector TEXT,
            type TEXT,
            message TEXT,
            severity TEXT,
            timestamp TEXT,
            is_read INTEGER
        )
    ''')
    conn.commit()
    conn.close()

init_db()

def evaluate_and_store_alerts():
    """
    Generate early warning alerts dynamically based on thresholds and store in SQLite.
    """
    db = get_sme_database()
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()

    new_alerts_inserted = 0

    for sme in db:
        # Evaluate rules
        alerts_to_create = []

        prob = sme["default_probability"]
        
        # 1. Default Probability Thresholds
        if prob > 0.50:
            alerts_to_create.append({
                "type": "CRITICAL",
                "message": f"Default probability exceeds 50% ({round(prob * 100, 1)}%)",
                "severity": "high",
            })
        elif prob >= 0.30:
            alerts_to_create.append({
                "type": "WARNING",
                "message": f"Default probability elevated ({round(prob * 100, 1)}%)",
                "severity": "medium",
            })
        else:
            alerts_to_create.append({
                "type": "INFO",
                "message": f"Risk is within acceptable bounds ({round(prob * 100, 1)}%)",
                "severity": "low",
            })

        # 2. Default probability increase > 5%
        trend = sme.get("risk_trend", [])
        if len(trend) >= 2:
            recent = trend[-1]
            previous = trend[-2]
            if (recent - previous) > 0.05:
                alerts_to_create.append({
                    "type": "WARNING",
                    "message": f"Risk score increased abruptly by >5% (+{round((recent - previous) * 100, 1)}%)",
                    "severity": "medium",
                })

        # 3. Negative Profit Margin
        if sme["profit_margin"] < 0:
            alerts_to_create.append({
                "type": "ALERT",
                "message": f"Negative profit margin: {round(sme['profit_margin'] * 100, 1)}%",
                "severity": "medium",
            })

        # 4. Cash flow ratio below threshold
        if sme["cash_flow_ratio"] < 0:
            alerts_to_create.append({
                "type": "CRITICAL",
                "message": f"Negative cash flow ratio: {sme['cash_flow_ratio']}",
                "severity": "high",
            })

        # Combine and store uniquely (use date + message hash as ID roughly)
        for idx, alert in enumerate(alerts_to_create):
            # Deterministic unique ID for today per SME + alert combination
            alert_id = f"{sme['id']}-{alert['type']}-{abs(hash(alert['message']))}-{datetime.now().strftime('%Y-%m-%d')}"
            
            c.execute("SELECT id FROM alerts WHERE id = ?", (alert_id,))
            if not c.fetchone():
                c.execute('''
                    INSERT INTO alerts (id, sme_id, company_name, sector, type, message, severity, timestamp, is_read)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ''', (
                    alert_id,
                    sme["id"],
                    sme["company_name"],
                    sme["sector"],
                    alert["type"],
                    alert["message"],
                    alert["severity"],
                    datetime.now().isoformat(),
                    0
                ))
                new_alerts_inserted += 1

    conn.commit()
    conn.close()

@router.get("/alerts")
async def get_alerts():
    """Get all early warning alerts."""
    evaluate_and_store_alerts()
    
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    c = conn.cursor()
    c.execute("SELECT * FROM alerts ORDER BY timestamp DESC")
    rows = c.fetchall()
    conn.close()
    
    return [{**dict(ix), "is_read": bool(ix["is_read"])} for ix in rows]

@router.get("/alerts/summary")
async def get_alerts_summary():
    """Get alert counts by severity."""
    evaluate_and_store_alerts()
    
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    c = conn.cursor()
    c.execute("SELECT severity, is_read, COUNT(*) as count FROM alerts GROUP BY severity, is_read")
    rows = c.fetchall()
    conn.close()
    
    total = 0
    critical = 0
    warning = 0
    info = 0
    unread = 0
    
    for r in rows:
        count = r["count"]
        total += count
        if r["is_read"] == 0:
            unread += count
        if r["severity"] == "high":
            critical += count
        elif r["severity"] == "medium":
            warning += count
        elif r["severity"] == "low":
            info += count
            
    return {
        "total": total,
        "critical": critical,
        "warning": warning,
        "info": info,
        "unread": unread,
    }

@router.get("/alerts/sme/{sme_id}")
async def get_sme_alerts(sme_id: str):
    """Get alerts for a specific SME."""
    evaluate_and_store_alerts()
    
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    c = conn.cursor()
    c.execute("SELECT * FROM alerts WHERE sme_id = ? ORDER BY timestamp DESC", (sme_id,))
    rows = c.fetchall()
    conn.close()
    
    return [{**dict(ix), "is_read": bool(ix["is_read"])} for ix in rows]
