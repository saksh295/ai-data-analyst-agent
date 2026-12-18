"""Writes sample_data/sales_sample.csv.  Run from the project root:  python sample_data/generate_sample_data.py"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from data_processing.sample_data import make_sales_sample  # noqa: E402

if __name__ == "__main__":
    target = ROOT / "sample_data" / "sales_sample.csv"
    make_sales_sample().to_csv(target, index=False)
    print(f"Wrote {target}")
