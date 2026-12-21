from pathlib import Path

import torch
import torch.nn.functional as F

from models.dip_enhanced import DIPEnhanced
from utils.image import load_image, save_image
from utils.metrics import psnr


ROOT = Path(__file__).resolve().parents[1]

# Hyperparameters
STEPS = 1000
SKIP_CHANNELS = 4
NOISE_STD = 1 / 30
EMA_DECAY = 0.99


def fit(y, steps):
    torch.manual_seed(42)

    # Initialize network
    model = DIPEnhanced(
        skip_channels=SKIP_CHANNELS
    ).cuda()

    # Fixed base input
    z = torch.rand(
        1, 32, 256, 256,
        device="cuda"
    ) * 0.1

    # Random generator for input perturbation
    gen = torch.Generator(device="cuda").manual_seed(2026)

    # Optimizer
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=0.003
    )

    # Exponential moving average
    ema = None

    # Training
    for t in range(1, steps + 1):
        optimizer.zero_grad()

        # Input noise regularization
        noise = torch.randn(
            z.shape,
            device="cuda",
            generator=gen
        )

        pred = model(z + NOISE_STD * noise)

        # Reconstruction loss
        loss = F.mse_loss(pred, y)

        loss.backward()
        optimizer.step()

        # Update EMA
        with torch.no_grad():
            if ema is None:
                ema = pred.detach().clone()
            else:
                ema.lerp_(pred, 1 - EMA_DECAY)

        if t % 100 == 0:
            print(f"Step {t:4d} | Loss {loss.item():.6f}")

    # Final output without input perturbation
    with torch.no_grad():
        raw = model(z)

    return raw, ema


def run(name, steps):
    # Load clean image
    x = load_image(ROOT / "data" / "clean" / f"{name}.png")

    # Add Gaussian noise
    torch.manual_seed(42)

    y = (x + (25 / 255) * torch.randn_like(x)).clamp(0, 1)

    # Train enhanced DIP
    raw, ema = fit(y, steps)

    # Evaluation
    print(
        f"{name} | "
        f"Noisy {psnr(y, x):.2f} | "
        f"Raw {psnr(raw, x):.2f} | "
        f"EMA {psnr(ema, x):.2f} dB"
    )

    # Save images
    folder = ROOT / "task1" / "results" / "denoising_enhanced" / name
    folder.mkdir(parents=True, exist_ok=True)

    save_image(x, folder / "clean.png")
    save_image(y, folder / "noisy.png")
    save_image(raw, folder / "raw.png")
    save_image(ema, folder / "dip.png")


if __name__ == "__main__":
    for name in ["dev", "test1", "test2", "test3"]:
        run(name, STEPS)
