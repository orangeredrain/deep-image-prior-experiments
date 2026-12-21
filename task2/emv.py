import torch


class EMV:
    def __init__(self, alpha=0.1, patience=60):
        self.alpha = alpha
        self.patience = patience

        self.ema = 0
        self.emv = 0
        self.innovation = 0

        self.best_emv = float("inf")
        self.best_step = 0

        self.wait = 0
        self.decision_step = None

    @torch.no_grad()
    def update(self, image, step):
        alpha = self.alpha

        # Innovation
        diff = image - self.ema
        self.innovation = diff.square().mean().item()

        # Exponential moving variance
        self.emv = (
            (1 - alpha) * self.emv
            + alpha * (1 - alpha) * self.innovation
        )

        # Exponential moving average
        self.ema = (
            (1 - alpha) * self.ema
            + alpha * image
        )

        # Early stopping
        if self.decision_step is None:
            if self.emv < self.best_emv:
                self.best_emv = self.emv
                self.best_step = step
                self.wait = 0
            else:
                self.wait += 1

            if self.wait >= self.patience:
                self.decision_step = step
