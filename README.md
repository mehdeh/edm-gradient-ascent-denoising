# EDM Denoiser Gradient Ascent

This project demonstrates gradient ascent on a pretrained EDM (Elucidating the Design Space of Diffusion-Based Generative Models) denoising model to iteratively move noisy images towards denoised versions.

## Overview

The code performs the following steps:
1. Loads a pretrained EDM denoising model (CIFAR-10 unconditional)
2. Loads clean images from CIFAR-10 dataset
3. Adds Gaussian noise to the images
4. Performs gradient ascent on the log probability to denoise the images
5. Saves all intermediate and final results to an experiment directory

## Features

- **CLI Interface**: Full command-line interface with configurable parameters
- **Modular Design**: Clean, well-structured code following best practices
- **Experiment Tracking**: Automatic creation of experiment directories with timestamps
- **Comprehensive Logging**: Saves original, noisy, intermediate, and final images
- **Flexible Configuration**: Customize noise level, learning rate, iterations, and image indices

## Installation

### Prerequisites

- Python 3.8+
- CUDA-capable GPU (recommended)
- Conda environment

### Dependencies

Install the required packages:

```bash
pip install torch torchvision numpy matplotlib
```

Or if using conda:

```bash
conda install pytorch torchvision -c pytorch
conda install numpy matplotlib
```

### Project Structure

```
edm_denoiser_gradient/
├── edm_denoiser_gradient.py    # Main script
├── dnnlib/                      # EDM utilities
├── torch_utils/                 # PyTorch utilities
├── pretrain_models/             # Pretrained model storage
├── data/                        # CIFAR-10 dataset
├── experiments/                 # Experiment results
│   └── exp_YYYYMMDD_HHMMSS_sigma*_iter*_lr*/
│       ├── original.png
│       ├── noisy.png
│       ├── iter_001/
│       │   ├── updated_x.png
│       │   └── denoised.png
│       ├── iter_002/
│       └── final.png
└── README.md
```

## Usage

### Basic Usage

Run with default parameters:

```bash
python edm_denoiser_gradient.py
```

This will:
- Use sigma=3.0 for noise
- Run 5 gradient ascent iterations
- Use learning rate of 1.0
- Process CIFAR-10 test images at indices [20, 21, 22, 23]

### Custom Parameters

#### Adjust Noise Level

```bash
python edm_denoiser_gradient.py --sigma 5.0
```

#### Change Number of Iterations

```bash
python edm_denoiser_gradient.py --num-iterations 10
```

#### Modify Learning Rate

```bash
python edm_denoiser_gradient.py --lr 0.5
```

#### Select Different Images

```bash
python edm_denoiser_gradient.py --indices 0 1 2 3 4 5 6 7
```

#### Combined Parameters

```bash
python edm_denoiser_gradient.py --sigma 4.0 --num-iterations 15 --lr 0.8 --indices 10 11 12 13
```

### Advanced Options

#### Custom Model Path

```bash
python edm_denoiser_gradient.py --model-path pretrain_models/my_model.pkl
```

#### Custom Model URL

```bash
python edm_denoiser_gradient.py --model-url https://example.com/model.pkl
```

## Command-Line Arguments

| Argument | Type | Default | Description |
|----------|------|---------|-------------|
| `--model-path` | str | `pretrain_models/edm-cifar10-32x32-uncond-ve.pkl` | Local path to pretrained model |
| `--model-url` | str | NVIDIA EDM URL | URL to download model if not found locally |
| `--sigma` | float | 3.0 | Standard deviation of Gaussian noise |
| `--lr` | float | 1.0 | Learning rate for gradient ascent |
| `--num-iterations` | int | 5 | Number of gradient ascent iterations |
| `--indices` | int+ | [20, 21, 22, 23] | CIFAR-10 image indices to process |

## Output

Each experiment creates a timestamped directory in `experiments/` with the following structure:

- `original.png`: Clean input images
- `noisy.png`: Images after adding Gaussian noise
- `iter_XXX/`: Directory for each iteration containing:
  - `updated_x.png`: Images after gradient update
  - `denoised.png`: Denoised output from the model
- `final.png`: Final result after all iterations

### Experiment Directory Naming

Format: `exp_YYYYMMDD_HHMMSS_sigma{value}_iter{count}_lr{rate}`

Example: `exp_20260103_143052_sigma3.0_iter5_lr1.00`

## Algorithm Details

The gradient ascent algorithm maximizes the log probability of the noisy images under the learned distribution:

1. **Forward Pass**: Pass current noisy image through the denoising model
2. **Gradient Computation**: Calculate gradient of log probability:
   ```
   ∇_x log p(x) = -(x - D(x, σ)) / σ²
   ```
   where D(x, σ) is the denoised output
3. **Update Step**: Move in the direction of the gradient:
   ```
   x ← x + lr × ∇_x log p(x)
   ```
4. **Repeat**: Iterate for specified number of steps

## Model Information

The default pretrained model is:
- **Name**: EDM CIFAR-10 32×32 Unconditional VE
- **Source**: NVIDIA Research
- **Architecture**: NCSN++ (Noise Conditional Score Network)
- **Training**: Variance Exploding (VE) formulation
- **Size**: ~200-300 MB

On first run, the model will be automatically downloaded and cached in `pretrain_models/`.

## Examples

### Example 1: Light Denoising

```bash
python edm_denoiser_gradient.py --sigma 2.0 --num-iterations 3
```

### Example 2: Heavy Denoising

```bash
python edm_denoiser_gradient.py --sigma 5.0 --num-iterations 20 --lr 0.5
```

### Example 3: Large Batch

```bash
python edm_denoiser_gradient.py --indices 0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15
```

## Troubleshooting

### CUDA Out of Memory

If you encounter CUDA memory errors, try:
- Reducing the number of images: `--indices 0 1 2 3`
- Running on CPU (slower): The code automatically falls back to CPU if CUDA is unavailable

### Model Download Issues

If the model fails to download:
1. Check your internet connection
2. Manually download from the URL in the error message
3. Place it in `pretrain_models/edm-cifar10-32x32-uncond-ve.pkl`

### Import Errors

Ensure all dependencies are installed:
```bash
pip install torch torchvision numpy matplotlib
```

## References

- **EDM Paper**: [Elucidating the Design Space of Diffusion-Based Generative Models](https://arxiv.org/abs/2206.00364)
- **Official Repository**: [NVlabs/edm](https://github.com/NVlabs/edm)

## License

This project uses pretrained models from NVIDIA Research. Please refer to the original EDM repository for licensing information.

## Citation

If you use this code or the EDM models, please cite:

```bibtex
@inproceedings{karras2022edm,
  title={Elucidating the Design Space of Diffusion-Based Generative Models},
  author={Karras, Tero and Aittala, Miika and Aila, Timo and Laine, Samuli},
  booktitle={Proc. NeurIPS},
  year={2022}
}
```

## Contact

For issues or questions, please open an issue in the repository.

