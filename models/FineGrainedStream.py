# : models/AdvancedFeatureExtractors.py

import torch
import torch.nn as nn
import torch.nn.functional as F

class LocalFocusModule(nn.Module):
    """
    “”
    “”“”
    """
    def __init__(self, channels: int):
        super().__init__()
        self.channels = channels
        
        # 1x1
        self.attention_conv = nn.Sequential(
            nn.Conv1d(channels * 2, channels, kernel_size=1),
            nn.ReLU(),
            nn.Conv1d(channels, 1, kernel_size=1)
        )
        
        # 
        self.fusion_conv = nn.Sequential(
            nn.Conv1d(channels * 2, channels, kernel_size=1, bias=False),
            nn.BatchNorm1d(channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, vib_segment, cur_segment):
        # 
        x_cat = torch.cat([vib_segment, cur_segment], dim=1)
        
        # --- 1.  ---
        # 
        attn_weights = torch.softmax(self.attention_conv(x_cat), dim=2)

        # vibcur
        base_features = vib_segment + cur_segment
        weighted_features = base_features * attn_weights
        # : (Batch, 1, T_segment)
        self.last_attn_weights = attn_weights.detach().cpu()
        # --- 2.  ---
        # 
        peak_features, _ = torch.max(base_features, dim=2, keepdim=True)
        # 
        peak_features = peak_features.expand_as(base_features)

        # --- 3.  ---
        focused_features = self.fusion_conv(torch.cat([weighted_features, peak_features], dim=1))
        
        return focused_features


class FocusedFineGrainedStream(nn.Module):
    """
    
    LocalFocusModule
    """
    def __init__(self, channels: int, num_segments: int = 4):
        super().__init__()
        self.num_segments = num_segments
        self.local_focus_module = LocalFocusModule(channels=channels)

    def forward(self, vib_feat_seq, cur_feat_seq):
        vib_segments = torch.chunk(vib_feat_seq, self.num_segments, dim=2)
        cur_segments = torch.chunk(cur_feat_seq, self.num_segments, dim=2)

        processed_segments = []
        # 
        weights_buffer = []
        for vib_seg, cur_seg in zip(vib_segments, cur_segments):
            focused_seg = self.local_focus_module(vib_seg, cur_seg)
            processed_segments.append(focused_seg)
            # 
            weights_buffer.append(self.local_focus_module.last_attn_weights)
        # 
        focused_fine_grained_seq = torch.cat(processed_segments, dim=2)
        # 
        self.full_attention_weights = torch.cat(weights_buffer, dim=2)
        return focused_fine_grained_seq