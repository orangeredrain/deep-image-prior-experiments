from pathlib import Path

import torch
import torch.nn.functional as F

from models.dip import DIP
from utils.image import load_image, save_image
from utils.metrics import psnr


ROOT = Path(__file__).resolve().parents[1]


def fit(y, steps):
    torch.manual_seed(42)

    # Initialize network
    model = DIP().cuda()

    # Fixed random input
    z = torch.rand(1, 32, 256, 256, device="cuda") * 0.1

    # Optimizer
    optimizer = torch.optim.Adam(model.parameters(), lr=0.003)

    # Training
    for t in range(1, steps + 1):
        optimizer.zero_grad()

        pred = model(z)
        loss = F.mse_loss(pred, y)

        loss.backward()
        optimizer.step()

        if t % 10 == 0:
            print(f'Step {t:4d} | Loss {loss.item():.6f}')

    # Final output
    with torch.no_grad():
        return model(z)


def run(name, steps):
    # Load clean image
    x = load_image(ROOT / "data" / "clean" / f"{name}.png")

    # Add Gaussian noise
    torch.manual_seed(42)

    noise = torch.randn_like(x)
    y = (x + (25 / 255) * noise).clamp(0, 1)

    # Train DIP
    result = fit(y, steps)

    # Evaluation
    print(f"Noisy PSNR: {psnr(y, x):.2f} dB")
    print(f"DIP   PSNR: {psnr(result, x):.2f} dB")

    # Save images
    folder = ROOT / "task1" / "results" / "denoising" / name
    folder.mkdir(parents=True, exist_ok=True)

    save_image(x, folder / "clean.png")
    save_image(y, folder / "noisy.png")
    save_image(result, folder / "dip.png")


if __name__ == '__main__':
    run("dev", steps=120)
    run("test1", steps=120)
    run("test2", steps=120)
    run("test3", steps=120)
