"""Stage `wordclouds`: one cloud per class, from the train set."""
import hydra
import pandas as pd

from utils import save_wordclouds


@hydra.main(config_path="../conf", config_name="config", version_base="1.3")
def main(cfg):
    train = pd.read_csv(f"{cfg.data.prepared_dir}/ml/train.csv", keep_default_na=False)
    save_wordclouds(train["text"], train["label"], cfg.data.labels, "plots/wordclouds", cfg.seed)


if __name__ == "__main__":
    main()
