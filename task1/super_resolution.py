from pathlib import Path

import torch
import torch.nn.functional as F

from models.dip import DIP
from utils.image import load_image, save_image
from utils.metrics import psnr


ROOT = Path(__file__).resolve().parents[1]

# Hyperparameters
STEPS = 1000
LR = 0.003
SCALE = 4


def downsample(x):
    return F.interpolate(
        x,
        scale_factor=1 / SCALE,
        mode="bicubic",
        align_corners=False,
        antialias=True
    )


def upsample(y):
    return F.interpolate(
        y,
        scale_factor=SCALE,
        mode="bicubic",
        align_corners=False
    ).clamp(0, 1)


def fit(y, steps):
    torch.manual_seed(42)

    # Initialize network
    model = DIP().cuda()

    # Fixed random input
    z = torch.rand(1, 32, 256, 256, device="cuda") * 0.1

    # Optimizer
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)

    # Training
    for t in range(1, steps + 1):
        optimizer.zero_grad()

        # Predict high-resolution image
        pred = model(z)

        # Downsample prediction
        pred_lr = downsample(pred)

        # Reconstruction Loss
        loss = F.mse_loss(pred_lr, y)

        loss.backward()
        optimizer.step()

        if t % 100 == 0:
            print(f'Step {t:4d} | Loss {loss.item():.6f}')

    # Final output
    with torch.no_grad():
        return model(z).clamp(0, 1)


def run(name, steps):
    print(f"\nImage: {name}")

    # Load high-resolution image
    x = load_image(ROOT / "data" / "clean" / f"{name}.png")

    # Generate low-resolution observation
    y = downsample(x)

    # Bicubic baseline
    baseline = upsample(y)

    # Train DIP
    result = fit(y, steps)

    # Evaluation
    baseline_psnr = psnr(baseline, x)
    dip_psnr = psnr(result, x)

    print(f"Bicubic PSNR: {baseline_psnr:.2f} dB")
    print(f"DIP     PSNR: {dip_psnr:.2f} dB")
    print(f"Improvement:  {dip_psnr - baseline_psnr:+.2f} dB")

    # Save images
    folder = ROOT / "task1" / "results" / "super_resolution" / name
    folder.mkdir(parents=True, exist_ok=True)

    save_image(x, folder / "clean.png")
    save_image(y, folder / "lr.png")
    save_image(baseline, folder / "bicubic.png")
    save_image(result, folder / "dip.png")

    return baseline_psnr, dip_psnr


if __name__ == "__main__":
    # Development image
    run("dev", STEPS)

    # Test images
    results = []

    for name in ["test1", "test2", "test3"]:
        results.append(run(name, STEPS))

    # Mean PSNR on test images
    mean_baseline = sum(r[0] for r in results) / len(results)
    mean_dip = sum(r[1] for r in results) / len(results)

    print("\nMean PSNR on test images")
    print(f"Bicubic:     {mean_baseline:.2f} dB")
    print(f"DIP:         {mean_dip:.2f} dB")
    print(f"Improvement: {mean_dip - mean_baseline:+.2f} dB")
