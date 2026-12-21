# Deep Image Prior Experiments

This project fits an untrained convolutional network to each degraded image. It compares three restoration tasks and tests whether exponential moving variance (EMV) can select a useful denoising checkpoint without seeing the clean image.

[View all comparisons, training curves and tables (PDF)](figures/DIP_results.pdf)

## Denoising at σ = 50

| Noisy input | EMV selection | Final iteration | Ground truth |
| --- | --- | --- | --- |
| ![Noisy butterfly](task3/results/test2/noisy.png) | ![EMV at step 137](task3/results/test2/selected.png) | ![Output at step 1000](task3/results/test2/final.png) | ![Clean butterfly](task3/results/test2/clean.png) |

## Experiments

1. [Image restoration](task1/results) compares basic and enhanced denoising, 4× super-resolution and inpainting of a central 96 × 96 hole in a 256 × 256 image.
2. [Early stopping](task2/results/emv/summary.csv) tracks EMV over 1,000 iterations at σ = 25. The selected step is the checkpoint retained by EMV. The decision comes after 60 steps without improvement. Training continues for evaluation.
3. [Noise sensitivity](task3/results/summary.csv) compares the same three test images at σ = 25 and 50.

PSNR in dB. The oracle uses the clean reference to find the highest PSNR in the run. It is used only for evaluation.

| Image | σ | EMV | Oracle | Step 1,000 |
| --- | ---: | ---: | ---: | ---: |
| Mountain lake | 25 | 30.07 | 30.16 | 23.21 |
| Butterfly | 25 | 28.47 | 28.81 | 24.23 |
| Windows | 25 | 26.91 | 27.07 | 23.25 |
| Mountain lake | 50 | 26.61 | 27.02 | 16.03 |
| Butterfly | 50 | 25.20 | 25.29 | 16.94 |
| Windows | 50 | 22.69 | 22.70 | 16.01 |

## Running the experiments

Use Python with CUDA-enabled PyTorch and an NVIDIA GPU. Run the following commands from the repository root.

```bash
python -m pip install -r requirements.txt
python -m task1.denoising
python -m task1.denoising_enhanced
python -m task1.super_resolution
python -m task1.inpainting
python -m task2.early_stopping
python -m task3.noise_level
```

Task 3 reads the included Task 2 summary for σ = 25 and runs σ = 50. Rerunning scripts replaces the corresponding result files. Task 2 also writes about 3.15 GB of intermediate outputs locally. These files are excluded from Git.

## Data

The [source manifest](data/manifest.csv) lists CBSD68, Set14 and Urban100 images with their source URLs and checksums. The [crop manifest](data/clean_manifest.csv) identifies the development image and three test crops in [data/clean](data/clean). The [observations](data/observations) directory includes noisy arrays and metadata. The training scripts generate noise from the clean crops at runtime.
