# viideo/utils.py

import numpy as np
import torch
import torch.nn.functional as F
from scipy.special import gamma
import os
import urllib.request
import cv2

def get_device():
    """Automatically select the best available device."""
    if torch.cuda.is_available():
        device = torch.device("cuda")
        print("✅ Using NVIDIA GPU (CUDA)")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
        print("✅ Using Apple GPU (MPS)")
    else:
        device = torch.device("cpu")
        print("✅ Using CPU")
    return device

def gaussian_kernel(size: int, sigma: float, device) -> torch.Tensor:
    """Creates a 2D Gaussian kernel as a PyTorch tensor."""
    ax = torch.arange(-size // 2 + 1., size // 2 + 1., device=device)
    xx, yy = torch.meshgrid(ax, ax, indexing='xy')
    kernel = torch.exp(-(xx**2 + yy**2) / (2. * sigma**2))
    # Reshape for conv2d: (out_channels, in_channels, H, W)
    return (kernel / torch.sum(kernel)).unsqueeze(0).unsqueeze(0)


def estimate_aggd_param_torch(vecs: torch.Tensor, device) -> torch.Tensor:
    """
    Vectorized AGGD parameter estimation on GPU using PyTorch.
    `vecs` is a batch of blocks: [num_blocks, block_size_flat]
    """
    # Pre-calculate lookup table on the correct device
    gam = torch.arange(0.2, 5.01, 0.01, device=device)
    # Using torch.lgamma (log-gamma) for better numerical stability
    r_gam = torch.exp(2 * torch.lgamma(2. / gam) - torch.lgamma(1. / gam) - torch.lgamma(3. / gam))

    # Vectorized statistics
    # Mask for positive and negative values
    pos_mask = vecs > 0
    neg_mask = vecs < 0

    # Count of positive/negative values per block, add epsilon to avoid division by zero
    num_pos = torch.sum(pos_mask, dim=1)
    num_neg = torch.sum(neg_mask, dim=1)
    eps = 1e-6

    # Calculate std for left and right side of the distribution
    left_std = torch.sqrt(torch.sum((vecs * neg_mask)**2, dim=1) / (num_neg + eps))
    right_std = torch.sqrt(torch.sum((vecs * pos_mask)**2, dim=1) / (num_pos + eps))

    # Handle cases where one side is all zeros
    zeros_mask = (left_std == 0) | (right_std == 0)

    # Calculate gammahat and rhat for all blocks at once
    gammahat = left_std / (right_std + eps)
    rhat = (torch.mean(torch.abs(vecs), dim=1)**2) / (torch.mean(vecs**2, dim=1) + eps)
    
    rhatnorm = (rhat * (gammahat**3 + 1) * (gammahat + 1)) / ((gammahat**2 + 1)**2 + eps)
    
    # Vectorized search for the best alpha
    # `rhatnorm` has shape [num_blocks, 1]
    # `r_gam` has shape [len(gam)]
    # Broadcasting calculates the difference for all combinations
    diff = (rhatnorm.unsqueeze(1) - r_gam)**2
    array_position = torch.argmin(diff, dim=1)
    alpha = gam[array_position]

    # Calculate final beta values
    # Using torch.lgamma for stability
    beta_l = left_std * torch.exp(0.5 * (torch.lgamma(1./alpha) - torch.lgamma(3./alpha)))
    beta_r = right_std * torch.exp(0.5 * (torch.lgamma(1./alpha) - torch.lgamma(3./alpha)))
    
    # Assemble the result tensor
    result = torch.stack([alpha, beta_l, beta_r], dim=1)
    
    # If a block had no variance on one side, its result is invalid (inf)
    result[zeros_mask] = float('inf')
    
    return result


    
def torch_corr(x, y):
    """Calculate Pearson correlation between two matrices of features on GPU."""
    mean_x = torch.mean(x, dim=0)
    mean_y = torch.mean(y, dim=0)
    xm = x - mean_x
    ym = y - mean_y
    r_num = torch.sum(xm * ym, dim=0)
    r_den = torch.sqrt(torch.sum(xm**2, dim=0) * torch.sum(ym**2, dim=0))
    # Add a small epsilon to avoid division by zero
    r = r_num / (r_den + 1e-8)
    return r


def _preprocess_frame(frame: np.ndarray, target_size=(448, 448)) -> np.ndarray:
    """
    Center-crops and resizes a single frame to the target size.
    """
    h, w = frame.shape
    th, tw = target_size

    # 1. Center Crop
    # Determine the largest possible square crop from the center
    min_dim = min(h, w)
    start_x = w // 2 - min_dim // 2
    start_y = h // 2 - min_dim // 2
    cropped_frame = frame[start_y:start_y + min_dim, start_x:start_x + min_dim]

    # 2. Resize
    # If the cropped frame is not already the target size, resize it.
    # cv2.INTER_AREA is recommended for shrinking images.
    if cropped_frame.shape[0] != th or cropped_frame.shape[1] != tw:
        resized_frame = cv2.resize(cropped_frame, target_size, interpolation=cv2.INTER_AREA)
    else:
        resized_frame = cropped_frame
        
    return resized_frame

def mp4_frame_pair_generator(video_path: str, target_size=(448, 448)):
    """
    A generator that reads, preprocesses, and yields non-overlapping pairs of 
    grayscale frames.
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise IOError(f"Cannot open video file: {video_path}")

    while True:
        ret1, frame1_bgr = cap.read()
        ret2, frame2_bgr = cap.read()

        if not ret1 or not ret2:
            break

        # Convert to grayscale first
        y1_full = cv2.cvtColor(frame1_bgr, cv2.COLOR_BGR2GRAY)
        y2_full = cv2.cvtColor(frame2_bgr, cv2.COLOR_BGR2GRAY)
        
        # Apply preprocessing to each frame
        y1_processed = _preprocess_frame(y1_full, target_size)
        y2_processed = _preprocess_frame(y2_full, target_size)
        
        yield y1_processed, y2_processed
        
    cap.release()