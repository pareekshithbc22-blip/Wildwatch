import os
import sys
import json
from fastapi import APIRouter, HTTPException

# Point directly to D:\pareekshith\Project\canopyos\ghost_population
GHOST_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "ghost_population"))
if GHOST_DIR not in sys.path:
    sys.path.insert(0, GHOST_DIR)

from ghost_population_engine import run_ghost_population_pipeline

router = APIRouter(prefix="/api/ghost-population", tags=["Ghost Population Mission 02"])
REPORT_PATH = os.path.join(GHOST_DIR, "ghost_population_report.json")


@router.get("/report")
def get_ghost_population_report():
    """Returns the cached offline Mission 02 report (runs pipeline if missing)."""
    if not os.path.exists(REPORT_PATH):
        return run_ghost_population_pipeline(GHOST_DIR)
    with open(REPORT_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


@router.post("/recompute")
def recompute_ghost_population():
    """Re-runs the full offline cleaning, occupancy model, and 30-unit MILP optimizer."""
    if not os.path.exists(os.path.join(GHOST_DIR, "detector_outputs.csv")):
        raise HTTPException(status_code=404, detail="Mission 02 CSV datasets not found.")
    return run_ghost_population_pipeline(GHOST_DIR)