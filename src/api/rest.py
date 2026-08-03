"""
REST API for the Data Quality Copilot.

Deliberately thin -- every endpoint just calls into core.py, which itself
calls into the one canonical LangGraph agent. No business logic lives
here; this file's only job is HTTP request/response shape.
"""

from pathlib import Path

from fastapi import FastAPI, UploadFile, File, Form
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import pandas as pd

from core import check_record, retrieve_rule, list_rules, check_records_batch, REQUIRED_COLUMNS, suggest_column_mapping, get_random_record

app = FastAPI(title="Data Quality Copilot API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # local demo only -- would be scoped to a real frontend origin in production
    allow_methods=["*"],
    allow_headers=["*"],
)


class ShipmentRecord(BaseModel):
    shipment_id: str
    origin_country: str
    destination_country: str | None = None
    order_date: str
    delivery_date: str
    weight_kg: float
    quantity: int
    unit_price_usd: float
    total_value_usd: float
    carrier: str
    status: str


class RetrieveRuleRequest(BaseModel):
    query: str


@app.post("/check-record")
def api_check_record(record: ShipmentRecord):
    return check_record(record.model_dump())


@app.post("/retrieve-rule")
def api_retrieve_rule(request: RetrieveRuleRequest):
    return retrieve_rule(request.query)


@app.get("/rules")
def api_list_rules():
    return list_rules()


@app.get("/random-record")
def api_random_record(flagged: str = None):
    # flagged comes in as a query string: "true", "false", or omitted
    flagged_bool = {"true": True, "false": False}.get(flagged, None)
    return get_random_record(flagged=flagged_bool)


@app.post("/check-records-csv")
async def api_check_records_csv(file: UploadFile = File(...), column_mapping: str = Form(None)):
    raw = await file.read()

    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        return {
            "success": False,
            "error": "encoding_error",
            "message": "Could not read this file as UTF-8 text. Re-save the CSV with UTF-8 encoding and try again.",
        }

    try:
        df = pd.read_csv(pd.io.common.StringIO(text))
    except Exception as e:
        return {
            "success": False,
            "error": "parse_error",
            "message": f"Could not parse this as a CSV: {e}",
        }

    # If the user already confirmed a mapping (from a previous mismatch
    # response), apply it now -- renaming their columns to the expected
    # names -- before re-checking. Nothing is renamed silently on a first
    # upload; this path only runs after explicit confirmation.
    if column_mapping:
        import json
        mapping = json.loads(column_mapping)
        df = df.rename(columns=mapping)

    found_columns = list(df.columns)
    missing_columns = [c for c in REQUIRED_COLUMNS if c not in found_columns]
    unexpected_columns = [c for c in found_columns if c not in REQUIRED_COLUMNS]

    if missing_columns or unexpected_columns:
        suggestion = suggest_column_mapping(missing_columns, unexpected_columns)
        return {
            "success": False,
            "error": "column_mismatch",
            "expected_columns": REQUIRED_COLUMNS,
            "found_columns": found_columns,
            "missing_columns": missing_columns,
            "unexpected_columns": unexpected_columns,
            **suggestion,
        }

    # Reorder to the expected column order and replace NaN with None
    # (destination_country is allowed to be genuinely blank)
    df = df[REQUIRED_COLUMNS]
    records = df.where(pd.notnull(df), None).to_dict(orient="records")

    results = check_records_batch(records)
    return {"success": True, "row_count": len(results), "results": results}


@app.get("/health")
def health():
    return {"status": "ok"}
