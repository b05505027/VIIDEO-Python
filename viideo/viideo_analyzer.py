import cv2
import torch
import os
from .feature_extractor import compute_feature_vector
from .utils import get_device, mp4_frame_pair_generator, torch_corr

class VIIDEOAnalyzer:
    """A PyTorch-based class to compute the VIIDEO score on GPU or CPU."""
    def __init__(self, target_size=(448, 448), block_size=(18, 18), 
                 block_overlap=(8, 8), filt_length=7):
        self.device = get_device()
        self.target_size = target_size
        self.block_size = block_size
        self.block_overlap = block_overlap
        self.filt_length = filt_length
        self._fps = 30

    def _compute_score_vector(self, params):
        """Calculates the correlation vector from features using PyTorch."""
        num_params = len(params)
        if num_params <= 1: return torch.tensor([0.0], device=self.device)
        
        window_duration_seconds = 1.0 
        gap = max(1, int(window_duration_seconds * (self._fps / 2)))
        stride = max(1, round(gap / 4))

        score_vect = []
        for i in range(0, num_params, stride):
            f1_cum_list, f2_cum_list = [], []
            for j in range(i, min(i + gap, num_params - 1)):
                high_fr1 = params[j][:, :14]
                high_fr2 = params[j + 1][:, :14]
                low_fr1 = params[j][:, 14:]
                low_fr2 = params[j + 1][:, 14:]
                
                vec1 = torch.abs(high_fr1 - high_fr2)
                vec2 = torch.abs(low_fr1 - low_fr2)
                
                bad_indices = torch.any(torch.isinf(vec1) | torch.isnan(vec1) | torch.isinf(vec2) | torch.isnan(vec2), dim=1)
                if not torch.all(bad_indices):
                    f1_cum_list.append(vec1[~bad_indices, :])
                    f2_cum_list.append(vec2[~bad_indices, :])

            if f1_cum_list:
                f1_agg = torch.cat(f1_cum_list, dim=0).to(self.device)
                f2_agg = torch.cat(f2_cum_list, dim=0).to(self.device)
                if f1_agg.shape[0] > 1:
                    correlations = torch_corr(f1_agg, f2_agg)
                    score_vect.append(torch.mean(correlations))
                    
        return torch.stack(score_vect) if score_vect else torch.tensor([0.0], device=self.device)

    @staticmethod
    def _compute_final_score(score_vector):
        """Aggregates the score vector into a single final quality score."""
        if score_vector.numel() == 0: return 0.0
        tpscore = score_vector
        tpscore_shifted = torch.roll(tpscore, shifts=1, dims=0)
        tpscore_shifted[0] = tpscore[0]
        change_score = torch.abs(tpscore_shifted - tpscore)
        return (torch.nanmean(tpscore) + torch.nanmean(change_score)).item()

    def analyze(self, video_path: str) -> float:
        """Analyzes an MP4 video file and returns its VIIDEO quality score."""
        if not os.path.exists(video_path):
            raise FileNotFoundError(f"Video file not found: {video_path}")
        
        cap = cv2.VideoCapture(video_path)
        self._fps = cap.get(cv2.CAP_PROP_FPS) or 30
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap.release()

        print(f"Original Video Properties: {width}x{height} @ {self._fps:.2f} FPS")
        print(f"Analyzing at a standardized size of {self.target_size[0]}x{self.target_size[1]}")
        
        all_features = []
        print(f"Preprocessing and processing frame pairs from {os.path.basename(video_path)}...")
        
        # Pass the target_size to the generator
        for y1_processed, y2_processed in mp4_frame_pair_generator(video_path, self.target_size):
            feat_tensor = compute_feature_vector(
                y1_processed, y2_processed, self.block_size, self.block_overlap, self.filt_length, self.device
            )
            all_features.append(feat_tensor.cpu()) 
            
        if not all_features:
            print("Warning: No frames were processed. Is the video file valid?")
            return 0.0
            
        print("Computing score vector...")
        score_vector = self._compute_score_vector(all_features)
        
        print("Computing final score...")
        final_score = self._compute_final_score(score_vector)
        
        return final_score