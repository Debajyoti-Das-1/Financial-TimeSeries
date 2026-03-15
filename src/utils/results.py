import os
import pandas as pd


def append_results(config, dataset_cfg, metrics):

    results_path = "experiments/results.csv"

    row = {
        "experiment": config["experiment"]["name"],
        "model": config["model"]["type"],
        "dataset": dataset_cfg["name"],
        "horizon": config["horizon"],
        "RMSE": metrics["RMSE"],
        "MAE": metrics["MAE"],
    }

    if os.path.exists(results_path):
        df = pd.read_csv(results_path)
        df = pd.concat([df, pd.DataFrame([row])], ignore_index=True)
    else:
        df = pd.DataFrame([row])

    df.to_csv(results_path, index=False)

    print(f"\n✔ Results saved to {results_path}")