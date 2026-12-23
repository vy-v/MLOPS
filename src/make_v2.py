"""Build data version 2 in place: remove duplicated texts. Run once, then `dvc add`."""
import hydra
import pandas as pd


@hydra.main(config_path="../conf", config_name="config", version_base="1.3")
def main(cfg):
    df = pd.read_csv(cfg.data.raw_path, encoding="utf-8")
    key = df[cfg.data.text_col].str.lower().str.split().str.join(" ")
    out = df[~key.duplicated()]
    out.to_csv(cfg.data.raw_path, index=False)
    print(f"Removed {len(df) - len(out)} duplicated texts, {len(out)} rows left")


if __name__ == "__main__":
    main()
