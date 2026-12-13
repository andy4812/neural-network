"""Collect/verify the pinned ETTh1 snapshot and audit every forecasting window."""

import argparse
from pathlib import Path

from forecasting.artifacts import write_json
from forecasting.data import ETTh1Data, download_etth1
from forecasting.windows import audit_data


ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, default=ROOT/"data/ETTh1.csv")
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--output", type=Path, default=ROOT/"data/data_audit.json")
    args = parser.parse_args()
    if args.download:
        download_etth1(args.csv)
    data = ETTh1Data(args.csv)
    audit = audit_data(data)
    write_json(args.output, audit)
    print(f"PASS: {audit['rows']} hourly rows; pinned SHA256 matches; no cleaning required.")
    for split, record in audit["window_audits"].items():
        print(f"{split}: {record['count']} windows; all target boundaries passed; "
              f"regimes={record['regime_counts']}")
    print(f"Audit: {args.output.resolve()}")


if __name__ == "__main__":
    main()
