import numpy as np
import torch
from PIL import Image


def load_image(path):
    img = Image.open(path).convert('RGB')

    left = (img.width - 256) // 2
    top = (img.height - 256) // 2

    crop = img.crop((left, top, left + 256, top + 256))

    x = torch.from_numpy(np.array(crop))
    x = x.permute(2, 0, 1)[None].cuda() / 255.0

    return x


def save_image(x, path):
    rgb = x[0].permute(1, 2, 0).clamp(0, 1)
    array = (rgb * 255).round().byte().cpu().numpy()

    Image.fromarray(array).save(path)
