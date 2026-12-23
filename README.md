# BBC news classification: MLOps chain

Five topics, three models (TF-IDF + Logistic Regression, TF-IDF + Naive Bayes, BiLSTM).
Hydra holds the parameters, DVC the data and the pipeline, MLflow the runs, Git the history.

## Rebuild everything

```bash
# 1. clone and install (Python 3.11)
git clone <repo-url> && cd mlops-bbc
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 2. start MLflow (optional: without it, runs go to ./mlruns)
docker compose up -d            # UI on http://127.0.0.1:5000

# 3. restore the data: unzip the provided DVC remote anywhere, then
dvc remote add --local -d storage /absolute/path/to/dvc-remote
dvc pull

# 4. rebuild the models
dvc repro
```

The first run downloads the NLTK stopwords and WordNet, so it needs network access.
The BiLSTM stage is slow without a GPU. BERT is not part of the pipeline.

## Pipeline

`validate -> prepare -> features -> train@{logreg,naive_bayes} -> evaluate -> quality_gate`
and `validate -> prepare_dl -> train_lstm -> evaluate@lstm`. See `dvc dag`.

**Hydra and DVC.** Each stage runs a Hydra entry point that composes `conf/`.
`dvc.yaml` lists under `params:` the exact YAML files and keys the stage reads, so
changing a value reruns only the stages that depend on it.

## Experiments

```bash
# Hydra sweeps (one MLflow run per combination; needs `dvc repro` once before)
python src/train.py --multirun model=logreg model.C=0.5,2,8
python src/train.py --multirun model=naive_bayes model.alpha=0.1,0.5,1
python src/train.py --multirun model=lstm model.lstm_units=128,300

# DVC experiments
dvc exp run -S conf/model/logreg.yaml:C=8
dvc exp run -S conf/preprocess/default.yaml:ml.lemmatize=false
dvc exp run -S conf/preprocess/default.yaml:ml.remove_non_alpha=true
dvc exp show
```

A sweep overwrites `models/<name>`; run `dvc checkout` afterwards to restore it.

## Trace a run back to code and data

Each run has the tags `git_commit`, `git_dirty`, `data_md5`, `data_matches_dvc_file`.

```bash
git checkout <git_commit>
dvc checkout                     # or dvc pull
md5sum data/raw/bbc-text.csv     # equals the data_md5 tag
```

## Differences from the provided scripts

- `Main_ML.py` computes the link and non-letter cleaning but tokenizes the lowercased
  text instead. The default config reproduces this; both steps can be switched on.
- `Main_DL.py` maps `Sport`, `Business`, ... while the task lists lowercase labels.
- `Main_DL.py` early-stops on the test set and fits its tokenizer on all texts. Here both
  use training data only, so LSTM accuracy may be below the reference.

## Tests

```bash
pytest
```
