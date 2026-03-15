import torch
import os
import numpy as np


class Trainer:
    def __init__(
        self,
        model,
        train_loader,
        val_loader,
        config,
    ):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.config = config

        # device-selection
        device_type = self.config.get("device", {}).get("type", "auto")
        if device_type == "cuda":
            self.device = torch.device("cuda")
        elif device_type == "mps":
            self.device = torch.device("mps")
        elif device_type == "cpu":
            self.device = torch.device("cpu")
        else:
            # auto
            if torch.cuda.is_available():
                self.device = torch.device("cuda")
            elif torch.backends.mps.is_available():
                self.device = torch.device("mps")
            else:
                self.device = torch.device("cpu")
        print(f"\nUsing device: {self.device} \n")
        self.model.to(self.device)

        # Loss-function
        self.criterion = torch.nn.MSELoss()

        # Optimizer
        self.optimizer = torch.optim.Adam(
            self.model.parameters(),
            lr=self.config["training"]["learning_rate"],
        )

        self.epochs = self.config["training"]["epochs"]

        self.best_val_loss = float("inf")

        # Prepare checkpoint directory
        self.checkpoint_dir = "experiments/checkpoints"
        os.makedirs(self.checkpoint_dir, exist_ok=True)

        self.experiment_name = self.config["experiment"]["name"]

    def train(self):

        for epoch in range(self.epochs):

            train_loss = self._train_one_epoch()
            val_loss = self._validate()

            print(
                f"Epoch [{epoch+1}/{self.epochs}] "
                f"Train Loss: {train_loss:.6f} "
                f"Val Loss: {val_loss:.6f}"
            )

            # Save best model
            if val_loss < self.best_val_loss:
                self.best_val_loss = val_loss

                save_path = os.path.join(
                    self.checkpoint_dir,
                    f"{self.experiment_name}.pt",
                )

                torch.save(self.model.state_dict(), save_path)

                print(f"✔ Saved best model to {save_path}")

    def _train_one_epoch(self):
        self.model.train()
        total_loss = 0

        for X, y in self.train_loader:
            X = X.to(self.device)
            y = y.to(self.device)

            self.optimizer.zero_grad()

            try:
                output = self.model(X, y)   # models that support teacher forcing
            except TypeError:
                output = self.model(X)      # other models

            loss = self.criterion(output, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.optimizer.step()

            total_loss += loss.item()

        return total_loss / len(self.train_loader)

    def _validate(self):
        self.model.eval()
        total_loss = 0

        with torch.no_grad():
            for X, y in self.val_loader:
                X = X.to(self.device)
                y = y.to(self.device)

                output = self.model(X)

                loss = self.criterion(output, y)

                total_loss += loss.item()

        return total_loss / len(self.val_loader)
    

    def evaluate(self, test_loader):
        self.model.eval()
        preds = []
        targets = []

        with torch.no_grad():
            for X, y in test_loader:
                X = X.to(self.device)
                y = y.to(self.device)

                output = self.model(X)

                preds.append(output.cpu().numpy())
                targets.append(y.cpu().numpy())

        preds = np.concatenate(preds, axis=0)
        targets = np.concatenate(targets, axis=0)

        return preds, targets