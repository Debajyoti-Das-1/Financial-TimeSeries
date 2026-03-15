import numpy as np


def compute_metrics(preds, targets):

    preds = preds.reshape(-1)
    targets = targets.reshape(-1)

    mse = np.mean((preds - targets) ** 2)
    rmse = np.sqrt(mse)
    mae = np.mean(np.abs(preds - targets))


    return {
        "MSE": mse,
        "RMSE": rmse,
        "MAE": mae,
    }