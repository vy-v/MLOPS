"""Stage `quality_gate`: fail when the best test accuracy is under the threshold."""
import json
import sys
from pathlib import Path

import hydra

from utils import write_json


@hydra.main(config_path="../conf", config_name="config", version_base="1.3")
def main(cfg):
    scores = {p.stem: json.loads(p.read_text())["accuracy"] for p in Path("metrics").glob("*.json")
              if p.stem != "quality_gate"}
    best = max(scores, key=scores.get)
    passed = scores[best] >= cfg.data.min_accuracy
    write_json("reports/quality_gate.json",
               {"best_model": best, "accuracy": scores[best], "passed": passed})
    if not passed:
        print(f"Quality gate FAILED: {scores[best]:.4f} < {cfg.data.min_accuracy}")
        sys.exit(1)


if __name__ == "__main__":
    main()
