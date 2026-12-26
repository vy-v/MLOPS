"""Stage `evaluate`: metrics, confusion matrix and misclassified articles of one model."""
from pathlib import Path

import hydra
import pandas as pd

from utils import compute_metrics, save_confusion_matrix, write_json


@hydra.main(config_path="../conf", config_name="config", version_base="1.3")
def main(cfg):
    name = cfg.model.name
    pred = pd.read_csv(Path(cfg.data.models_dir) / name / "predictions.csv")
    write_json(f"metrics/{name}.json", compute_metrics(pred["actual"], pred["predicted"]))

    Path("plots").mkdir(exist_ok=True)
    pred[["actual", "predicted"]].to_csv(f"plots/confusion_{name}.csv", index=False)
    save_confusion_matrix(pred["actual"], pred["predicted"], cfg.data.labels,
                          f"plots/confusion_{name}.png")

    raw = pd.read_csv(cfg.data.raw_path, encoding="utf-8")
    errors = pred[pred["actual"] != pred["predicted"]].copy()
    errors["text"] = raw.loc[errors["id"], cfg.data.text_col].str.slice(0, 300).values
    errors.to_csv(f"plots/errors_{name}.csv", index=False)


if __name__ == "__main__":
    main()
