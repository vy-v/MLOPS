"""Stage `train`: fit one model, log the run in MLflow, save model and test predictions.

    python src/train.py model=logreg model.C=4
    python src/train.py --multirun model=logreg model.C=0.5,2,8
"""
import tempfile
from pathlib import Path

import hydra
import joblib
import pandas as pd
from hydra.core.hydra_config import HydraConfig
from omegaconf import OmegaConf
from scipy import sparse
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

from tracking import resolve_uri, run_tags
from utils import (compute_metrics, save_confusion_matrix, save_wordclouds, set_seed)


def build_classifier(model, seed):
    if model["name"] == "logreg":
        return LogisticRegression(C=model["C"], max_iter=model["max_iter"], random_state=seed)
    if model["name"] == "naive_bayes":
        return MultinomialNB(alpha=model["alpha"], fit_prior=model["fit_prior"])
    raise ValueError(f"Unknown model: {model['name']}")


def train_classical(cfg, out_dir):
    feats = Path(cfg.data.features_dir)
    y_train = pd.read_csv(feats / "y_train.csv")["label"]
    test = pd.read_csv(feats / "y_test.csv")
    clf = build_classifier(cfg.model, cfg.seed)
    clf.fit(sparse.load_npz(feats / "X_train.npz"), y_train)
    joblib.dump(clf, out_dir / "model.joblib")
    y_pred = clf.predict(sparse.load_npz(feats / "X_test.npz"))
    # vectorizer + classifier: the logged model accepts cleaned text directly
    full = Pipeline([("features", joblib.load(feats / "vectorizer.joblib")), ("clf", clf)])
    return test, y_pred, full


@hydra.main(config_path="../conf", config_name="config", version_base="1.3")
def main(cfg):
    import mlflow

    set_seed(cfg.seed)
    name = cfg.model.name
    out_dir = Path(cfg.data.models_dir) / name
    out_dir.mkdir(parents=True, exist_ok=True)

    mlflow.set_tracking_uri(resolve_uri(cfg.tracking))
    mlflow.set_experiment(cfg.tracking.experiment)
    with mlflow.start_run(run_name=name):
        mlflow.set_tags({**run_tags(cfg.data.raw_path), "model": name})
        resolved = OmegaConf.to_container(cfg, resolve=True)
        params = {"seed": cfg.seed, "test_size": cfg.data.test_size}
        for group in ("model", "features", "preprocess"):
            params.update({f"{group}.{k}": v for k, v in resolved[group].items()
                           if k != "keep_words"})
        mlflow.log_params(params)

        if cfg.model.kind == "lstm":
            from lstm import train_lstm

            test, y_pred, history = train_lstm(cfg, out_dir)
            for key, values in history.items():
                for step, value in enumerate(values):
                    mlflow.log_metric(key, float(value), step=step)
            mlflow.log_artifacts(str(out_dir), artifact_path="model")
            variant = "dl"
        else:
            test, y_pred, full = train_classical(cfg, out_dir)
            mlflow.sklearn.log_model(full, "model")
            variant = "ml"

        pd.DataFrame({"id": test["id"], "actual": test["label"], "predicted": y_pred}
                     ).to_csv(out_dir / "predictions.csv", index=False)
        mlflow.log_metrics(compute_metrics(test["label"], y_pred))

        with tempfile.TemporaryDirectory() as tmp:
            save_confusion_matrix(test["label"], y_pred, cfg.data.labels, f"{tmp}/confusion.png")
            train = pd.read_csv(f"{cfg.data.prepared_dir}/{variant}/train.csv",
                                keep_default_na=False)
            save_wordclouds(train["text"], train["label"], cfg.data.labels, tmp, cfg.seed)
            mlflow.log_artifacts(tmp, artifact_path="plots")
        mlflow.log_artifacts(str(Path(HydraConfig.get().runtime.output_dir) / ".hydra"),
                             artifact_path="hydra")


if __name__ == "__main__":
    main()
