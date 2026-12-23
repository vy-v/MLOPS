"""Stage `features`: TF-IDF fitted on the train set only."""
from pathlib import Path

import hydra
import joblib
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer
from sklearn.pipeline import Pipeline


def build_vectorizer(cfg):
    return Pipeline([
        ("count", CountVectorizer(ngram_range=(cfg["ngram_min"], cfg["ngram_max"]),
                                  min_df=cfg["min_df"], max_features=cfg["max_features"])),
        ("tfidf", TfidfTransformer(norm=cfg["norm"], sublinear_tf=cfg["sublinear_tf"])),
    ])


@hydra.main(config_path="../conf", config_name="config", version_base="1.3")
def main(cfg):
    in_dir = Path(cfg.data.prepared_dir) / "ml"
    out_dir = Path(cfg.data.features_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    # keep_default_na=False: an article cleaned to "" must stay a string
    train = pd.read_csv(in_dir / "train.csv", keep_default_na=False)
    test = pd.read_csv(in_dir / "test.csv", keep_default_na=False)

    vectorizer = build_vectorizer(cfg.features)
    sparse.save_npz(out_dir / "X_train.npz", vectorizer.fit_transform(train["text"]))
    sparse.save_npz(out_dir / "X_test.npz", vectorizer.transform(test["text"]))
    train[["id", "label"]].to_csv(out_dir / "y_train.csv", index=False)
    test[["id", "label"]].to_csv(out_dir / "y_test.csv", index=False)
    joblib.dump(vectorizer, out_dir / "vectorizer.joblib")


if __name__ == "__main__":
    main()
