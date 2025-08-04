import numpy as np
import torch
import torch.nn.functional as F
from .utils import estimate_aggd_param_torch, gaussian_kernel

def _compute_feat_vect_on_blocks_gpu(structdis_gpu, block_size, block_overlap, device):
    """
    Prepares blocks and calls the vectorized AGGD estimator on the GPU.
    """
    # Use unfold to create a view of the tensor as a batch of blocks (no copy)
    # This is a highly efficient way to create overlapping blocks
    H, W = structdis_gpu.shape
    bH, bW = block_size
    sH, sW = block_size[0] - block_overlap[0], block_size[1] - block_overlap[1]
    
    blocks = structdis_gpu.unfold(0, bH, sH).unfold(1, bW, sW)
    # Reshape to [num_blocks, block_height, block_width]
    blocks = blocks.contiguous().view(-1, bH, bW)
    # Flatten each block to [num_blocks, block_size_flat]
    blocks_flat = blocks.view(blocks.shape[0], -1)

    return estimate_aggd_param_torch(blocks_flat, device)

def compute_feature_vector(ydis1_np, ydis2_np, block_size, block_overlap, filt_length, device):
    """Extracts statistical features using PyTorch on the specified device."""
    ydis1 = torch.from_numpy(ydis1_np).float().to(device)
    ydis2 = torch.from_numpy(ydis2_np).float().to(device)
    window = gaussian_kernel(filt_length, filt_length / 6.0, device)
    
    featvect = []
    temporal_signal = (ydis1 - ydis2).unsqueeze(0).unsqueeze(0)

    for _ in range(2):
        mu_x = F.conv2d(temporal_signal, window, padding='same')
        mu_sq = mu_x**2
        sigma_x = torch.sqrt(torch.abs(F.conv2d(temporal_signal**2, window, padding='same') - mu_sq))
        structdis = ((temporal_signal - mu_x) / (sigma_x + 1.0)).squeeze(0).squeeze(0)
        
        # Features from the normalized signal
        feat = _compute_feat_vect_on_blocks_gpu(structdis, block_size, block_overlap, device)
        featvect.append(feat[:, 0]) # alpha
        featvect.append((feat[:, 1] + feat[:, 2]) / 2) # (beta_l + beta_r)/2
        
        # Features from products of shifted versions
        shifts = [(0, 1), (1, 0), (1, 1), (1, -1)]
        for shift in shifts:
            structdis_shifted = torch.roll(structdis, shifts=shift, dims=(0, 1))
            products = structdis * structdis_shifted
            feat_products = _compute_feat_vect_on_blocks_gpu(products, block_size, block_overlap, device)
            featvect.append(feat_products[:, 0])
            featvect.append(feat_products[:, 1])
            featvect.append(feat_products[:, 2])

        temporal_signal = mu_x
        
    return torch.cat([f.unsqueeze(1) for f in featvect], dim=1)