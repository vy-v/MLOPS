import hydra

from tracking import resolve_uri, run_tags


@hydra.main(config_path="../conf", config_name="config", version_base="1.3")
def main(cfg):
    import mlflow

    mlflow.set_tracking_uri(resolve_uri(cfg.tracking))
    mlflow.set_experiment(cfg.tracking.experiment)
    with mlflow.start_run(run_name=cfg.name):
        mlflow.set_tags({**run_tags(cfg.data.raw_path), "model": cfg.name,
                         "source": "external"})
        mlflow.log_metrics({"accuracy": cfg.accuracy, "macro_f1": cfg.macro_f1})


if __name__ == "__main__":
    main()
