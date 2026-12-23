"""Stage `validate`: Pandera schema on the raw data. Exits with code 1 on failure."""
import sys
from pathlib import Path

import hydra
import pandas as pd

from utils import write_json


def build_schema(text_col, label_col, labels):
    import pandera as pa

    return pa.DataFrameSchema({
        text_col: pa.Column(str, pa.Check(lambda s: s.str.strip().str.len() > 0,
                                          error="empty text"), nullable=False),
        label_col: pa.Column(str, pa.Check.isin(list(labels)), nullable=False),
    })


@hydra.main(config_path="../conf", config_name="config", version_base="1.3")
def main(cfg):
    import pandera as pa

    df = pd.read_csv(cfg.data.raw_path, encoding="utf-8")
    report = Path("reports/validation_failures.csv")
    report.parent.mkdir(exist_ok=True)
    report.unlink(missing_ok=True)
    try:
        build_schema(cfg.data.text_col, cfg.data.label_col, cfg.data.labels).validate(df, lazy=True)
    except pa.errors.SchemaErrors as err:
        err.failure_cases.to_csv(report, index=False)
        write_json("reports/validation.json", {"valid": False, "failures": len(err.failure_cases)})
        print(f"Validation FAILED, see {report}")
        sys.exit(1)
    write_json("reports/validation.json", {"valid": True, "rows": len(df)})


if __name__ == "__main__":
    main()
