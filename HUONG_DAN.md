# Các bước bạn cần tự chạy (không nộp file này)

Đặt `bbc-text.csv` vào `data/raw/`. Cài môi trường theo README, chạy `pytest`.

## 1. Git và dữ liệu v1
```bash
git init -b main
git add .gitignore README.md requirements.txt
git commit -m "Project skeleton and environment"
git add conf && git commit -m "Hydra configuration"
git add src/utils.py src/preprocessing.py src/prepare.py src/featurize.py
git commit -m "Preparation and feature stages"
git add src/tracking.py src/train.py src/lstm.py src/log_external.py docker-compose.yml
git commit -m "Training with MLflow tracking"
git add src/evaluate.py src/wordclouds.py tests && git commit -m "Evaluation and tests"

dvc init && git commit -m "Initialise DVC"
dvc add data/raw/bbc-text.csv
git add data/raw && git commit -m "Track raw data v1"
git tag data-v1
mkdir -p ../dvc-remote
dvc remote add --local -d storage "$(realpath ../dvc-remote)"
dvc push
```

## 2. Pipeline trên một feature branch
```bash
git switch -c feature/dvc-pipeline
git add src/validate.py src/quality_gate.py src/make_v2.py dvc.yaml
git commit -m "DVC pipeline with validation and quality gate"
dvc repro
git add dvc.lock metrics plots reports data && git commit -m "First reproducible run"
dvc push
git push -u origin feature/dvc-pipeline   # sau khi tạo repo GitHub và push main
```
Mở pull request trên GitHub, merge, rồi `git switch main && git pull && git tag baseline`.

## 3. Dữ liệu v2 và bằng chứng quay lại v1
```bash
python src/make_v2.py
dvc add data/raw/bbc-text.csv
dvc repro
git add data/raw dvc.lock metrics plots reports
git commit -m "Data v2: remove duplicated texts" && git tag data-v2
dvc push

git checkout data-v1 && dvc checkout && wc -c data/raw/bbc-text.csv
git checkout main && dvc checkout
rm -rf data/raw/bbc-text.csv .dvc/cache && dvc pull     # khôi phục từ remote
dvc metrics diff data-v1 data-v2
```
`data-v1` chưa có pipeline; muốn so sánh metrics giữa hai bản dữ liệu thì dùng
`dvc metrics diff baseline data-v2`.

## 4. Minh chứng cần chụp cho report
- `dvc dag`
- `dvc repro` lần hai (mọi stage bị skip)
- `dvc exp run -S conf/model/logreg.yaml:C=8` (chỉ train, evaluate, quality_gate liên quan chạy lại)
- `dvc exp show`, MLflow UI (bảng so sánh, tag của một run)
- Phá dữ liệu: sửa một dòng thành nhãn `weather`, chạy `dvc repro` (validate fail, không train),
  chụp `reports/validation_failures.csv`, rồi `dvc checkout data/raw/bbc-text.csv.dvc`

## 5. Chốt
Chọn cấu hình tốt nhất (`dvc exp apply <tên>`), `dvc repro`, commit, `git tag final`,
`git push --tags`, `dvc push`. Thử lại đúng 4 lệnh trong README trên một bản clone sạch.
Nén repo (kèm `.git`, không kèm data) và thư mục `dvc-remote`.
Nếu không chạy được LSTM trên máy, dùng Google Colab có GPU.
