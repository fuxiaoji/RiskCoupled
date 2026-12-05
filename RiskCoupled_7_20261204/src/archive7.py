"""Adapters for the frozen RiskCoupled archives."""
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
V6=ROOT.parent/"RiskCoupled_6_20261204"
V5=ROOT.parent/"RiskCoupled_5_20261204"
V4=ROOT.parent/"RiskCoupled_4_20261204"
V3=ROOT.parent/"RiskCoupled_3_20261204"
RESULT=ROOT/"results"
sys.dont_write_bytecode=True
sys.path.append(str(V6/"src"))
