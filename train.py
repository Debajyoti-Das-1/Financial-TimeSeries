import argparse
import os
import pandas as pd
import torch
from torch.utils.data import DataLoader

from src.utils.config import load_config
from src.utils.seed import set_seed
from src.data.split import split_dataframe
from src.data.dataset import TimeSeriesDataset

from src.models.lstm import LSTMModel
from src.models.cnn1d import CNN1DModel
from src.models.tcn import TCNModel
from src.models.transformer import TransformerModel
from src.models.informer_lite import InformerLite
from src.models.informer_02 import Informer02
from src.models.autoformer_lite import AutoformerEncoderOnly
from src.models.dst2v_transformer.dst2v_transformer import DST2VTransformer

from src.training.trainer import Trainer
from src.evaluation.metrics import compute_metrics
from src.utils.results import append_results


def main():

    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    args = parser.parse_args()

    config = load_config(args.config)

    # Reproducibility
    set_seed(config["experiment"]["seed"])

    # Loop over datasets sequentially
    base_experiment_name = config["experiment"]["name"]
    for dataset_cfg in config["datasets"]:

        print(f"\n\n==============================")
        print(f"Running on dataset: {dataset_cfg['name']}")
        print(f"==============================")

        # Load dataset
        df = pd.read_csv(dataset_cfg["path"])

        train_df, val_df, test_df = split_dataframe(
            df,
            train_ratio=config["split"]["train_ratio"],
            val_ratio=config["split"]["val_ratio"],
        )

        train_dataset = TimeSeriesDataset(
            train_df,
            window_size=config["window_size"],
            horizon=config["horizon"],
        )

        val_dataset = TimeSeriesDataset(
            val_df,
            window_size=config["window_size"],
            horizon=config["horizon"],
        )

        test_dataset = TimeSeriesDataset(
            test_df,
            window_size=config["window_size"],
            horizon=config["horizon"],
        )

        train_loader = DataLoader(
            train_dataset,
            batch_size=config["training"]["batch_size"],
            shuffle=True,
        )

        val_loader = DataLoader(
            val_dataset,
            batch_size=config["training"]["batch_size"],
            shuffle=False,
        )

        test_loader = DataLoader(
            test_dataset,
            batch_size=config["training"]["batch_size"],
            shuffle=False,
        )

        # Unique experiment name per dataset
        experiment_name = f"{base_experiment_name}_{dataset_cfg['name']}_h{config['horizon']}"
        config["experiment"]["name"] = experiment_name

        # Build model
        model_type = config["model"]["type"]

        if model_type == "lstm":
            model = LSTMModel(
                input_dim=dataset_cfg["input_dim"],
                hidden_dim=config["model"]["hidden_dim"],
                horizon=config["horizon"],
                num_layers=config["model"]["num_layers"],
                dropout=config["model"]["dropout"],
            )

        elif model_type == "cnn1d":
            model = CNN1DModel(
                input_dim=dataset_cfg["input_dim"],
                hidden_dim=config["model"]["hidden_dim"],
                horizon=config["horizon"],
            )

        elif model_type == "tcn":
            model = TCNModel(
                input_dim=dataset_cfg["input_dim"],
                hidden_dim=config["model"]["hidden_dim"],
                horizon=config["horizon"],
                num_levels=config["model"]["num_levels"],
                kernel_size=config["model"]["kernel_size"],
                dropout=config["model"]["dropout"],
            )
        
        elif model_type == "transformer":
            model = TransformerModel(
                input_dim=dataset_cfg["input_dim"],
                horizon=config["horizon"],
                d_model=config["model"]["d_model"],
                nhead=config["model"]["nhead"],
                num_layers=config["model"]["num_layers"],
                dim_feedforward=config["model"]["dim_feedforward"],
                dropout=config["model"]["dropout"],
            )

        elif model_type == "informer_lite":
            model = InformerLite(
                input_dim=dataset_cfg["input_dim"],
                horizon=config["horizon"],
                d_model=config["model"]["d_model"],
                n_heads=config["model"]["n_heads"],
                num_layers=config["model"]["num_layers"],
                dim_ff=config["model"]["dim_ff"],
                dropout=config["model"]["dropout"],
            )

        elif model_type == "informer_02":
            model = Informer02(
                seq_len=config["window_size"],
                input_dim=dataset_cfg["input_dim"],
                horizon=config["horizon"],
                d_model=config["model"]["d_model"],
                n_heads=config["model"]["n_heads"],
                num_layers=config["model"]["num_layers"],
                dim_ff=config["model"]["dim_ff"],
                dropout=config["model"]["dropout"],
                factor=config["model"]["factor"],
            )

        elif model_type == "autoformer_lite":
            model = AutoformerEncoderOnly(
                seq_len=config["window_size"],
                input_dim=dataset_cfg["input_dim"],
                horizon=config["horizon"],
                d_model=config["model"]["d_model"],
                n_heads=config["model"]["n_heads"],
                num_layers=config["model"]["num_layers"],
                dim_ff=config["model"]["dim_ff"],
                moving_avg=config["model"]["moving_avg"],
                dropout=config["model"]["dropout"],
            )

        elif model_type == "dst2v_transformer":
            model = DST2VTransformer(
                input_dim=dataset_cfg["input_dim"],
                output_dim=dataset_cfg["input_dim"],
                seq_len=config["window_size"],
                pred_len=config["horizon"],
                time_dim=config["model"]["time_dim"],
                d_model=config["model"]["d_model"],
                num_heads=config["model"]["num_heads"],
                d_ff=config["model"]["d_ff"],
                num_encoder_layers=config["model"]["num_encoder_layers"],
                num_decoder_layers=config["model"]["num_decoder_layers"],
                dropout=config["model"]["dropout"],
            )

        else:
            raise ValueError(f"Unknown model type: {model_type}")


        # load-trainer
        trainer = Trainer(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            config=config,
        )

        # Train
        trainer.train()

        # Load best checkpoint
        checkpoint_path = os.path.join(
            "experiments/checkpoints",
            f"{experiment_name}.pt",
        )

        model.load_state_dict(torch.load(checkpoint_path))

        # Evaluate
        preds, targets = trainer.evaluate(test_loader)

        metrics = compute_metrics(preds, targets)

        print("\n========== TEST RESULTS ==========")
        for k, v in metrics.items():
            print(f"{k}: {v:.6f}")

        append_results(config, dataset_cfg, metrics)

        # Free memory between datasets
        del model
        del trainer
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        elif torch.backends.mps.is_available():
            torch.mps.empty_cache()

        print("\n✔ Finished dataset:", dataset_cfg["name"])

    print("\n\n ✔ All datasets completed successfully! \n")


if __name__ == "__main__":
    main()