from pathlib import Path

import torch

from models.dip_inpainting import InpaintingDIP
from utils.image import load_image, save_image


ROOT = Path(__file__).resolve().parents[1]

# Hyperparameters
STEPS = 1000
LR = 0.1
HOLE_SIZE = 96


def create_mask(x):
    _, _, h, w = x.shape

    top = (h - HOLE_SIZE) // 2
    left = (w - HOLE_SIZE) // 2

    mask = torch.ones_like(x)

    mask[
        :, :,
        top:top + HOLE_SIZE,
        left:left + HOLE_SIZE
    ] = 0

    return mask


def linear_interpolation(y):
    _, _, h, w = y.shape

    top = (h - HOLE_SIZE) // 2
    bottom = top + HOLE_SIZE

    left = (w - HOLE_SIZE) // 2
    right = left + HOLE_SIZE

    result = y.clone()

    # Adjacent observed pixels
    left_pixels = y[:, :, top:bottom, left - 1:left]
    right_pixels = y[:, :, top:bottom, right:right + 1]

    # Interpolation weights
    alpha = torch.arange(
        1, HOLE_SIZE + 1,
        device=y.device,
        dtype=y.dtype
    ) / (HOLE_SIZE + 1)

    # Linear interpolation
    result[:, :, top:bottom, left:right] = (
        (1 - alpha) * left_pixels
        + alpha * right_pixels
    )

    return result


def masked_mse(pred, target, mask):
    error = (pred - target).square()

    return (error * mask).sum() / mask.sum()


def masked_psnr(pred, target, mask):
    mse = masked_mse(
        pred.clamp(0, 1),
        target,
        mask
    )

    return (-10 * torch.log10(mse)).item()


def fit(y, mask, steps):
    torch.manual_seed(42)

    # Initialize network
    model = InpaintingDIP().to(device=y.device, memory_format=torch.channels_last)

    # Fixed random input
    z = torch.rand(1, 32, 256, 256, device=y.device) * 0.1
    z = z.contiguous(memory_format=torch.channels_last)

    # Optimizer
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)

    # Training
    for t in range(1, steps + 1):
        optimizer.zero_grad()

        # Predict complete image
        pred = model(z)

        # Loss on observed pixels
        loss = masked_mse(pred, y, mask)

        loss.backward()
        optimizer.step()

        if t % 100 == 0:
            print(f"Step {t:4d} | Loss {loss.item():.8f}")

    # Final output
    with torch.no_grad():
        return model(z).clamp(0, 1)


def run(name, steps):
    print(f"\nImage: {name}")

    # Load clean image
    x = load_image(ROOT / "data" / "clean" / f"{name}.png")

    # Generate mask
    mask = create_mask(x)

    # Generate corrupted image
    y = mask * x

    # Linear interpolation baseline
    baseline = linear_interpolation(y)

    # Train DIP
    pred = fit(y, mask, steps)

    # Preserve observed pixels
    result = y + (1 - mask) * pred

    # Evaluation on missing pixels
    missing = 1 - mask

    baseline_psnr = masked_psnr(baseline, x, missing)
    dip_psnr = masked_psnr(result, x, missing)

    print(f"Baseline PSNR: {baseline_psnr:.2f} dB")
    print(f"DIP      PSNR: {dip_psnr:.2f} dB")
    print(f"Improvement:   {dip_psnr - baseline_psnr:+.2f} dB")

    # Save images
    folder = ROOT / "task1" / "results" / "inpainting" / name
    folder.mkdir(parents=True, exist_ok=True)

    save_image(x, folder / "clean.png")
    save_image(mask, folder / "mask.png")
    save_image(y, folder / "corrupted.png")
    save_image(baseline, folder / "baseline.png")
    save_image(pred, folder / "raw.png")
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
    print(f"Baseline:    {mean_baseline:.2f} dB")
    print(f"DIP:         {mean_dip:.2f} dB")
    print(f"Improvement: {mean_dip - mean_baseline:+.2f} dB")
