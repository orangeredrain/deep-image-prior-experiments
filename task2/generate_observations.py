"""Generate paired noisy inputs. Run from DIP-Project with
python -m task2.generate_observations [--names dev test1] [--sigmas 25 50]
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

DATA = Path(__file__).resolve().parents[1] / "data"
OBSERVATIONS = DATA / "observations"
SOURCES = {
    **{name: (f"clean/{name}.png", 42) for name in ("dev", "test1", "test2", "test3")},
    "extra1": ("CBSD68/0016.png", 104),
    "extra2": ("CBSD68/0044.png", 105),
    "extra3": ("Urban100/img_034.png", 106),
}


def checksum(array):
    return hashlib.sha256(array.tobytes()).hexdigest()


def generate(name, sigmas=(25, 50), output=OBSERVATIONS, device="cuda"):
    source, seed = SOURCES[name]
    with Image.open(DATA / source) as image:
        left = (image.width - 256) // 2
        top = (image.height - 256) // 2
        crop = image.convert("RGB").crop((left, top, left + 256, top + 256))
    x = torch.from_numpy(np.array(crop)).permute(2, 0, 1)[None].to(device) / 255.
    # Preserve the original tensor layout and reuse one noise sample per image.
    with torch.random.fork_rng(devices=[x.device.index] if x.is_cuda else []):
        torch.random.default_generator.manual_seed(seed)
        if x.is_cuda:
            torch.cuda.manual_seed(seed)
        noise = torch.randn_like(x)
    sample = checksum(noise.cpu().numpy())
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    for sigma in sigmas:
        y = (x + (sigma / 255) * noise).clamp(0, 1)[0].cpu().numpy()
        path = output / f"{name}_{sigma}.npy"
        meta = path.with_suffix(".json")
        record = dict(seed=seed, sample=sample, obs=checksum(y))
        if path.exists() and not np.array_equal(np.load(path), y):
            raise FileExistsError(f"Different observation at {path}. Use --output.")
        if meta.exists() and json.loads(meta.read_text()) != record:
            raise FileExistsError(f"Different metadata at {meta}. Use --output.")
        if not path.exists():
            np.save(path, y)
        if not meta.exists():
            meta.write_text(json.dumps(record), encoding="utf-8")
        print(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--names", nargs="+", choices=SOURCES, default=list(SOURCES))
    parser.add_argument("--sigmas", nargs="+", type=int, default=[25, 50])
    parser.add_argument("--output", type=Path, default=OBSERVATIONS)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda",
                        help="Use CUDA to reproduce the original noise. CPU draws differ.")
    args = parser.parse_args()
    if min(args.sigmas) < 0:
        parser.error("Noise levels must be nonnegative.")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA unavailable. Use --device cpu for a different noise sample.")
    for name in args.names:
        generate(name, args.sigmas, args.output, args.device)
