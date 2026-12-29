"""Fine-tune BERT on the BBC news data, outside the DVC pipeline. Needs a GPU.

    python train_bert.py --data bbc-text.csv

The split is the one of src/prepare.py (test_size 0.25, random_state 42). Part of the
training set is held out to pick the best epoch; the test set is evaluated once.
"""
import argparse
import hashlib
import json
import random
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
import torch
import transformers
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          get_linear_schedule_with_warmup)

LABELS = ["business", "entertainment", "politics", "sport", "tech"]
DATA_V2_MD5 = "b4d650461313850a9174855d5d31afac"
SEED = 42


def loader(frame, tokenizer, max_len, batch_size, shuffle):
    rows = list(zip(frame["text"].fillna(""), frame["category"].map(LABELS.index)))

    def collate(batch):
        texts, targets = zip(*batch)
        enc = tokenizer(list(texts), truncation=True, max_length=max_len,
                        padding=True, return_tensors="pt")
        enc["labels"] = torch.tensor(targets)
        return enc

    return DataLoader(rows, batch_size=batch_size, shuffle=shuffle, collate_fn=collate)


@torch.no_grad()
def predict(model, batches, device):
    model.eval()
    preds, targets, loss, n = [], [], 0.0, 0
    for batch in batches:
        batch = batch.to(device)
        out = model(**batch)
        size = len(batch["labels"])
        loss += out.loss.item() * size
        n += size
        preds += out.logits.argmax(-1).tolist()
        targets += batch["labels"].tolist()
    return np.array(targets), np.array(preds), loss / n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="bbc-text.csv")
    ap.add_argument("--model", default="bert-base-uncased")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--max-len", type=int, default=512)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--out", default="bert_outputs")
    args = ap.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("No GPU. In Colab: Runtime > Change runtime type > T4 GPU.")
    device = torch.device("cuda")

    md5 = hashlib.md5(Path(args.data).read_bytes()).hexdigest()
    if md5 != DATA_V2_MD5:
        raise SystemExit(f"This is not data-v2 (md5 {md5}, expected {DATA_V2_MD5}).")

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)

    df = pd.read_csv(args.data, encoding="utf-8")
    train, test = train_test_split(df, test_size=0.25, random_state=SEED)
    fit, val = train_test_split(train, test_size=0.1, random_state=SEED,
                                stratify=train["category"])
    print(f"fit {len(fit)}  val {len(val)}  test {len(test)}")

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model, num_labels=len(LABELS)).to(device)

    fit_batches = loader(fit, tokenizer, args.max_len, args.batch_size, True)
    val_batches = loader(val, tokenizer, args.max_len, args.batch_size, False)
    test_batches = loader(test, tokenizer, args.max_len, args.batch_size, False)

    steps = len(fit_batches) * args.epochs
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    scheduler = get_linear_schedule_with_warmup(optimizer, int(0.1 * steps), steps)
    scaler = torch.amp.GradScaler("cuda")

    best, best_state, history = None, None, []
    for epoch in range(1, args.epochs + 1):
        model.train()
        total = 0.0
        for batch in fit_batches:
            batch = batch.to(device)
            optimizer.zero_grad()
            with torch.autocast("cuda"):
                loss = model(**batch).loss
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            total += loss.item()

        y_val, p_val, val_loss = predict(model, val_batches, device)
        val_acc = float(accuracy_score(y_val, p_val))
        history.append({"epoch": epoch, "loss": total / len(fit_batches),
                        "val_loss": val_loss, "val_accuracy": val_acc})
        print(history[-1])
        score = (val_acc, -val_loss)
        if best is None or score > best:
            best = score
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    y_true, y_pred, _ = predict(model, test_batches, device)

    result = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
        "n_fit": len(fit), "n_val": len(val), "n_test": len(test),
        "data_md5": md5, "seed": SEED, "model": args.model, "epochs": args.epochs,
        "batch_size": args.batch_size, "max_len": args.max_len, "lr": args.lr,
        "history": history,
        "gpu": torch.cuda.get_device_name(0),
        "versions": {"torch": torch.__version__, "transformers": transformers.__version__,
                     "scikit-learn": sklearn.__version__, "pandas": pd.__version__},
    }
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    pd.DataFrame({"id": test.index, "actual": [LABELS[i] for i in y_true],
                  "predicted": [LABELS[i] for i in y_pred]}
                 ).to_csv(out / "predictions.csv", index=False)
    disp = ConfusionMatrixDisplay.from_predictions(
        [LABELS[i] for i in y_true], [LABELS[i] for i in y_pred],
        labels=LABELS, xticks_rotation=45, cmap="Blues")
    disp.figure_.tight_layout()
    disp.figure_.savefig(out / "confusion_bert.png", dpi=150)
    plt.close(disp.figure_)
    shutil.make_archive(args.out, "zip", out)
    print(f"accuracy {result['accuracy']:.4f}  macro_f1 {result['macro_f1']:.4f}")
    print(f"Download {args.out}.zip")


if __name__ == "__main__":
    main()
