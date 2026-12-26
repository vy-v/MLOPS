"""Seeds, JSON output, metrics and plots shared by the stages."""
import json
import random
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, f1_score


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n")


def compute_metrics(y_true, y_pred):
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
    }


def save_confusion_matrix(y_true, y_pred, labels, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    disp = ConfusionMatrixDisplay.from_predictions(
        y_true, y_pred, labels=list(labels), xticks_rotation=45, cmap="Blues")
    disp.figure_.tight_layout()
    disp.figure_.savefig(path, dpi=150)
    plt.close(disp.figure_)


def save_wordclouds(texts, labels, classes, out_dir, seed):
    """One word cloud per class."""
    from wordcloud import WordCloud

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for label in classes:
        joined = " ".join(t for t, y in zip(texts, labels) if y == label)
        if joined.strip():
            cloud = WordCloud(width=800, height=400, random_state=seed, background_color="white")
            cloud.generate(joined).to_file(str(out_dir / f"wordcloud_{label}.png"))
