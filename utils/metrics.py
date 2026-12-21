import torch


def psnr(pred, target):
    mse = (pred.clamp(0, 1) - target).square().mean()
    return (-10 * torch.log10(mse)).item()
