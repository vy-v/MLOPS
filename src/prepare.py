"""Stages `prepare` and `prepare_dl`: split, then clean.

Run with `+variant=ml` or `+variant=dl`. Both use the same seed and test size,
so the two variants contain exactly the same articles in train and test.
"""
from pathlib import Path

import hydra
import pandas as pd
from omegaconf import OmegaConf
from sklearn.model_selection import train_test_split

from preprocessing import clean_dl, clean_ml, ensure_nltk


@hydra.main(config_path="../conf", config_name="config", version_base="1.3")
def main(cfg):
    variant = cfg.get("variant", "ml")
    pre = OmegaConf.to_container(cfg.preprocess, resolve=True)
    df = pd.read_csv(cfg.data.raw_path, encoding="utf-8")
    train, test = train_test_split(df, test_size=cfg.data.test_size, random_state=cfg.seed)

    ensure_nltk()
    clean = {"ml": clean_ml, "dl": clean_dl}[variant]
    out_dir = Path(cfg.data.prepared_dir) / variant
    out_dir.mkdir(parents=True, exist_ok=True)
    for split, part in [("train", train), ("test", test)]:
        texts = clean(part[cfg.data.text_col].fillna("").tolist(), pre[variant], pre["keep_words"])
        pd.DataFrame({"id": part.index, "text": texts, "label": part[cfg.data.label_col].values}
                     ).to_csv(out_dir / f"{split}.csv", index=False)


if __name__ == "__main__":
    main()
