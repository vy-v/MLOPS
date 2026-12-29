# BBC news classification: MLOps chain

Requirements: Python 3.11. Unzip `mlops-bbc.zip` and `dvc-remote.zip` in the same folder.

## Rebuild everything

### 1. Unpack and install

```bash
unzip mlops-bbc.zip
unzip dvc-remote.zip
cd mlops-bbc
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

On Apple Silicon, use an arm64 Python (TensorFlow x86_64 does not run under Rosetta).

### 2. Start MLflow

With Docker:

```bash
docker compose up -d
```

Or locally, in a second terminal with the same environment:

```bash
mlflow server --host 127.0.0.1 --port 5000
```

Without any server, runs are recorded in `./mlruns`.

### 3. Restore the data

```bash
dvc remote add --local -f -d storage ../dvc-remote
dvc pull
```

### 4. Rebuild the models

```bash
dvc repro
```

Outputs restored by `dvc pull` are skipped. Use `dvc repro -f` to train everything again.

## Tests

```bash
pytest
```

## Results

| Model | Accuracy | Macro F1 |
|---|---|---|
| Logistic Regression | 99.06% | 98.96% |
| Multinomial Naive Bayes | 98.87% | 98.69% |
| BiLSTM | 97.18% | 97.08% |
| BERT (outside the pipeline) | 98.31% | 98.23% |

## BERT

`bert/train_bert.py` was run once on a Colab GPU, outside the DVC pipeline.
Its outputs and library versions are in `bert/`. The model weights are not included.
