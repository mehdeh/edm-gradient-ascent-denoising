"""
EDM Denoiser Gradient Ascent

This script demonstrates gradient ascent on a pretrained EDM denoising model
to move noisy images towards denoised versions.
"""

import sys
import os
import argparse
from datetime import datetime
from pathlib import Path

import torch
import torchvision
import torchvision.transforms as transforms
from torchvision.utils import make_grid
import pickle
import numpy as np
import matplotlib.pyplot as plt

# Get the project's root directory
PROJECT_DIR = Path(__file__).parent.resolve()

# Add project directory to Python path for imports
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

import dnnlib


##################################################
# Configuration Constants
##################################################

class Config:
    """Default configuration values"""
    SIGMA = 3.0
    LEARNING_RATE = 1.0
    NUM_ITERATIONS = 5
    CIFAR10_INDICES = [20, 21, 22, 23]
    EPSILON = 1e-8
    
    # Model configuration
    MODEL_URL = "https://nvlabs-fi-cdn.nvidia.com/edm/pretrained/edm-cifar10-32x32-uncond-ve.pkl"
    MODEL_PATH = "pretrain_models/edm-cifar10-32x32-uncond-ve.pkl"
    
    # Data configuration
    DATA_ROOT = "data"
    EXPERIMENTS_DIR = "experiments"
    
    # Image grid configuration
    GRID_NROW = 4
    FIG_SIZE = (8, 8)


##################################################
# Utility Functions
##################################################

def normalize_batch_01(x: torch.Tensor) -> torch.Tensor:
    """
    Min-max normalization for a batch of images so that each image
    is scaled between 0 and 1 independently.

    Parameters:
    -----------
    x : torch.Tensor
        Input images of shape (batch_size, channels, height, width)

    Returns:
    --------
    torch.Tensor
        Min-max normalized images with the same shape as x
    """
    batch_size = x.shape[0]
    x_reshaped = x.view(batch_size, -1)
    min_vals = x_reshaped.min(dim=1, keepdim=True)[0].view(batch_size, 1, 1, 1)
    max_vals = x_reshaped.max(dim=1, keepdim=True)[0].view(batch_size, 1, 1, 1)
    return (x - min_vals) / (max_vals - min_vals + Config.EPSILON)


def save_image_grid(imgs: torch.Tensor, save_path: Path, nrow: int = 4):
    """
    Saves a batch of images as a grid to the specified path.

    Parameters:
    -----------
    imgs : torch.Tensor
        A batch of images of shape (batch_size, channels, height, width)
    save_path : Path
        Path where the image will be saved
    nrow : int
        Number of images per row in the grid
    """
    img_grid = make_grid(imgs, nrow=nrow, padding=1)
    img_np = img_grid.permute(1, 2, 0).cpu().numpy()

    plt.figure(figsize=Config.FIG_SIZE)
    # Normalize for visualization
    img_normalized = (img_np - img_np.min()) / (img_np.max() - img_np.min() + Config.EPSILON)
    plt.imshow(img_normalized)
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(save_path, bbox_inches='tight', dpi=150)
    plt.close()
    print(f"Saved: {save_path}")


def create_experiment_dir(sigma: float, num_iterations: int, lr: float) -> Path:
    """
    Creates an experiment directory with timestamp and parameters.

    Parameters:
    -----------
    sigma : float
        Noise level
    num_iterations : int
        Number of gradient ascent iterations
    lr : float
        Learning rate

    Returns:
    --------
    Path
        Path to the created experiment directory
    """
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    exp_name = f"exp_{timestamp}_sigma{sigma:.1f}_iter{num_iterations}_lr{lr:.2f}"
    exp_dir = PROJECT_DIR / Config.EXPERIMENTS_DIR / exp_name
    exp_dir.mkdir(parents=True, exist_ok=True)
    print(f"\nExperiment directory: {exp_dir}")
    return exp_dir


##################################################
# Model Loading
##################################################

def load_edm_model(model_path: Path, model_url: str, device: torch.device) -> torch.nn.Module:
    """
    Loads a pretrained EDM denoising model from a local path.
    If the model file does not exist, downloads it from the given URL.

    Parameters:
    -----------
    model_path : Path
        Local path where the model file should be stored
    model_url : str
        URL to download the model file if it does not exist
    device : torch.device
        Device to which the model will be moved

    Returns:
    --------
    torch.nn.Module
        Loaded denoising model in eval mode
    """
    # Check if the model file already exists
    if model_path.exists():
        print(f"Loading model from: {model_path}")
        with open(model_path, "rb") as f:
            net = pickle.load(f)['ema'].to(device)
    else:
        print(f"Model not found at {model_path}")
        print(f"Downloading from: {model_url}")
        
        # Download the model
        with dnnlib.util.open_url(model_url) as f:
            net = pickle.load(f)['ema'].to(device)
        
        # Save the downloaded model
        model_path.parent.mkdir(parents=True, exist_ok=True)
        with open(model_path, "wb") as f:
            pickle.dump({'ema': net}, f)
        print(f"Model saved to: {model_path}")

    net.eval()
    return net


##################################################
# Data Loading
##################################################

def load_cifar10_images(
    root: str,
    indices: list,
    train: bool = False
) -> torch.Tensor:
    """
    Loads a subset of CIFAR-10 images with given indices.

    Parameters:
    -----------
    root : str
        Directory where CIFAR-10 dataset is stored
    indices : list of int
        List of indices to select specific images
    train : bool
        Whether to load training data (True) or test data (False)

    Returns:
    --------
    torch.Tensor
        A batch of selected CIFAR-10 images
    """
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
    ])

    dataset = torchvision.datasets.CIFAR10(
        root=root,
        train=train,
        download=True,
        transform=transform
    )

    images = torch.stack([dataset[i][0] for i in indices])
    print(f"Loaded {len(indices)} images with shape: {images.shape}")
    return images


##################################################
# Noise Handling
##################################################

def add_gaussian_noise(
    images: torch.Tensor,
    sigma: float,
    device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Adds Gaussian noise to input images.

    Parameters:
    -----------
    images : torch.Tensor
        Clean images (batch of images)
    sigma : float
        Standard deviation of the Gaussian noise
    device : torch.device
        Device on which computations should run

    Returns:
    --------
    tuple[torch.Tensor, torch.Tensor]
        (noisy_images, sigma_tensor)
    """
    sigma_tensor = torch.tensor([sigma], dtype=torch.float64, device=device)
    noise = torch.randn_like(images, device=device)
    sigma_broadcast = sigma_tensor[:, None, None, None]
    noisy_images = images.to(device) + sigma_broadcast * noise
    noisy_images = noisy_images.to(torch.float64)
    
    return noisy_images, sigma_tensor


##################################################
# Gradient Ascent
##################################################

def run_gradient_ascent(
    x_cur: torch.Tensor,
    model: torch.nn.Module,
    sigma: torch.Tensor,
    lr: float,
    num_iterations: int,
    exp_dir: Path
) -> torch.Tensor:
    """
    Performs gradient ascent to move x_cur towards the maximum
    of the denoising model's log probability.

    Parameters:
    -----------
    x_cur : torch.Tensor
        Initial noisy images
    model : torch.nn.Module
        Pretrained denoising model
    sigma : torch.Tensor
        Standard deviation parameter
    lr : float
        Learning rate for gradient updates
    num_iterations : int
        Number of gradient ascent iterations
    exp_dir : Path
        Directory to save intermediate results

    Returns:
    --------
    torch.Tensor
        Updated images after all iterations
    """
    print(f"\n{'='*60}")
    print("Starting Gradient Ascent")
    print(f"{'='*60}")
    
    for i in range(num_iterations):
        # Denoise current x using the model
        with torch.no_grad():
            denoised = model(x_cur, sigma, class_labels=None).to(torch.float64)

        # Compute gradient of log pdf
        # grad_log_p(x) = -(x - denoised) / sigma^2
        grad_log_pdf = -(x_cur - denoised) / (sigma ** 2)

        # Update x in the direction of the gradient (ascent)
        x_cur = x_cur + lr * grad_log_pdf

        # Compute gradient norms for monitoring
        grad_norms = torch.norm(grad_log_pdf.view(grad_log_pdf.shape[0], -1), dim=1)
        
        print(f"\nIteration {i+1}/{num_iterations}")
        print(f"  Gradient L2 norms: {grad_norms.cpu().numpy()}")
        
        # Save intermediate results
        iter_dir = exp_dir / f"iter_{i+1:03d}"
        iter_dir.mkdir(exist_ok=True)
        
        save_image_grid(
            normalize_batch_01(x_cur.detach()),
            iter_dir / "updated_x.png",
            nrow=Config.GRID_NROW
        )
        save_image_grid(
            normalize_batch_01(denoised.detach()),
            iter_dir / "denoised.png",
            nrow=Config.GRID_NROW
        )

    print(f"\n{'='*60}")
    print("Gradient Ascent Completed")
    print(f"{'='*60}\n")
    
    return x_cur


##################################################
# Main Pipeline
##################################################

def main(args):
    """
    Main function to run the denoiser gradient ascent experiment.
    
    Parameters:
    -----------
    args : argparse.Namespace
        Command-line arguments
    """
    # Setup device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}\n")

    # Create experiment directory
    exp_dir = create_experiment_dir(args.sigma, args.num_iterations, args.lr)

    # Load the denoising model
    model_path = PROJECT_DIR / args.model_path
    model = load_edm_model(model_path, args.model_url, device)

    # Load CIFAR-10 images
    images = load_cifar10_images(
        root=str(PROJECT_DIR / Config.DATA_ROOT),
        indices=args.indices,
        train=False
    )

    # Save original images
    print("\nSaving original images...")
    save_image_grid(
        normalize_batch_01(images),
        exp_dir / "original.png",
        nrow=Config.GRID_NROW
    )

    # Add noise to images
    print(f"\nAdding Gaussian noise (sigma={args.sigma})...")
    noisy_images, sigma_tensor = add_gaussian_noise(images, args.sigma, device)
    
    # Save noisy images
    save_image_grid(
        normalize_batch_01(noisy_images),
        exp_dir / "noisy.png",
        nrow=Config.GRID_NROW
    )

    # Run gradient ascent
    final_images = run_gradient_ascent(
        x_cur=noisy_images,
        model=model,
        sigma=sigma_tensor,
        lr=args.lr,
        num_iterations=args.num_iterations,
        exp_dir=exp_dir
    )

    # Save final results
    print("Saving final results...")
    save_image_grid(
        normalize_batch_01(final_images),
        exp_dir / "final.png",
        nrow=Config.GRID_NROW
    )

    print(f"\n✓ Experiment completed successfully!")
    print(f"  Results saved to: {exp_dir}")


##################################################
# CLI Entry Point
##################################################

def parse_arguments():
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="EDM Denoiser Gradient Ascent Experiment",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    # Model parameters
    parser.add_argument(
        "--model-path",
        type=str,
        default=Config.MODEL_PATH,
        help="Local path to the pretrained model"
    )
    parser.add_argument(
        "--model-url",
        type=str,
        default=Config.MODEL_URL,
        help="URL to download the model if not found locally"
    )
    
    # Noise parameters
    parser.add_argument(
        "--sigma",
        type=float,
        default=Config.SIGMA,
        help="Standard deviation of Gaussian noise"
    )
    
    # Optimization parameters
    parser.add_argument(
        "--lr",
        type=float,
        default=Config.LEARNING_RATE,
        help="Learning rate for gradient ascent"
    )
    parser.add_argument(
        "--num-iterations",
        type=int,
        default=Config.NUM_ITERATIONS,
        help="Number of gradient ascent iterations"
    )
    
    # Data parameters
    parser.add_argument(
        "--indices",
        type=int,
        nargs="+",
        default=Config.CIFAR10_INDICES,
        help="CIFAR-10 image indices to use"
    )
    
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_arguments()
    main(args)
