import csv
from pathlib import Path

import torch
import torch.nn.functional as F

from models.dip import DIP
from utils.image import load_image, save_image
from utils.metrics import psnr
from task2.emv import EMV


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "task2" / "results" / "emv"


def fit(y, steps=1000, log_interval=10):
    torch.manual_seed(42)

    # Initialize DIP
    model = DIP().to(y.device)

    # Fixed random input
    z = torch.rand(
        1, 32, 256, 256,
        device=y.device
    ) * 0.1

    # Optimizer
    optimizer = torch.optim.Adam(model.parameters(), lr=0.003)

    # Early stopping criterion
    stopper = EMV(alpha=0.1, patience=60)

    images = []
    history = []

    for t in range(steps + 1):
        optimizer.zero_grad()

        pred = model(z)
        loss = F.mse_loss(pred, y)

        if t > 0:
            # Update EMV
            stopper.update(pred, t)

            # Save checkpoint
            images.append(pred.detach().cpu().clone())

            # Record training history
            record = {
                "step": t,
                "loss": loss.item(),
                "emv": stopper.emv,
                "innovation": stopper.innovation,
                "best_emv": stopper.best_emv,
                "best_step": stopper.best_step,
                "wait": stopper.wait,
                "stopped": int(stopper.decision_step is not None)
            }

            history.append(record)

            # Print training history
            if t % log_interval == 0:
                print(
                    f"Step {t:4d} | "
                    f"Loss: {record['loss']:.8f} | "
                    f"EMV: {record['emv']:.8f} | "
                    f"Innovation: {record['innovation']:.8f} | "
                    f"Best EMV: {record['best_emv']:.8f} | "
                    f"Best Step: {record['best_step']:4d} | "
                    f"Wait: {record['wait']:3d} | "
                    f"Stopped: {record['stopped']}"
                )

            # Report early stopping decision
            if stopper.decision_step == t:
                print(f"\nEarly stopping triggered at step {t}")
                print(f"Selected checkpoint: {stopper.best_step}")
                print(f"Minimum EMV: {stopper.best_emv:.8f}\n")

        if t == steps:
            break

        loss.backward()
        optimizer.step()

    return images, history, stopper


def run(name, steps=1000, sigma=25, log_interval=10, results=RESULTS, save_checkpoints=True):
    print(f"\nImage: {name}")
    print(f"Noise level: {sigma}/255\n")

    folder = results / name
    folder.mkdir(parents=True, exist_ok=True)

    # Load clean image
    x = load_image(ROOT / "data" / "clean" / f"{name}.png")

    # Generate noisy observation
    torch.manual_seed(42)

    noise = torch.randn_like(x)
    y = (x + sigma / 255 * noise).clamp(0, 1)

    # Train DIP
    images, history, stopper = fit(y, steps, log_interval)

    # Fix the stopping decision before evaluation
    selected_step = stopper.best_step

    decision_step = (
        stopper.decision_step
        if stopper.decision_step is not None
        else steps
    )

    # Evaluate PSNR after training
    x = x.cpu()

    for record, image in zip(history, images):
        record["psnr"] = float(psnr(image.clamp(0, 1), x))

    # Find oracle checkpoint
    oracle = max(history, key=lambda row: row["psnr"])
    oracle_step = oracle["step"]

    # Get selected, oracle and final images
    selected = images[selected_step - 1]
    best = images[oracle_step - 1]
    final = images[-1]

    # Save images
    save_image(x, folder / "clean.png")
    save_image(y.cpu(), folder / "noisy.png")
    save_image(selected, folder / "selected.png")
    save_image(best, folder / "oracle.png")
    save_image(final, folder / "final.png")

    # Save training history
    with open(
        folder / "history.csv",
        "w",
        newline="",
        encoding="utf-8"
    ) as f:
        writer = csv.DictWriter(f, fieldnames=history[0].keys())
        writer.writeheader()
        writer.writerows(history)

    if save_checkpoints:
        torch.save(torch.cat(images, dim=0), folder / "checkpoints.pt")

    # Quantitative results
    selected_psnr = history[selected_step - 1]["psnr"]
    oracle_psnr = oracle["psnr"]
    final_psnr = history[-1]["psnr"]

    result = {
        "image": name,
        "sigma": sigma,
        "decision_step": decision_step,
        "selected_step": selected_step,
        "oracle_step": oracle_step,
        "triggered": int(stopper.decision_step is not None),
        "selected_psnr": selected_psnr,
        "oracle_psnr": oracle_psnr,
        "final_psnr": final_psnr,
        "psnr_gap": oracle_psnr - selected_psnr
    }

    # Print results
    print("\n========== Results ==========")

    for key, value in result.items():
        if isinstance(value, float):
            print(f"{key:20s} {value:.6f}")
        else:
            print(f"{key:20s} {value}")

    print("=============================\n")

    return result


if __name__ == "__main__":
    results = []

    for name in ["dev", "test1", "test2", "test3"]:
        result = run(
            name,
            steps=1000,
            sigma=25,
            log_interval=10
        )

        results.append(result)

    # Save summary
    with open(
        RESULTS / "summary.csv",
        "w",
        newline="",
        encoding="utf-8"
    ) as f:
        writer = csv.DictWriter(f, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)
