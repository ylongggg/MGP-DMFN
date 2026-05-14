#!/usr/bin/python
# -*- coding:utf-8 -*-

import torch
import torch.nn as nn


class FFM_1D(nn.Module):
    """
     (Feature Fusion Module for 1D Signals)
    
    :
    - QK/V
    - 
    - 
    - 
    """

    def __init__(self, channels: int, num_heads: int, sr_ratio: int = 2):
        super().__init__()
        assert channels % num_heads == 0, f"channels ({channels}) must be divisible by num_heads ({num_heads})"
        
        self.channels = channels
        self.num_heads = num_heads
        self.sr_ratio = sr_ratio
        self.head_dim = channels // num_heads
        self.scale = self.head_dim ** -0.5

        # Q
        self.q_vib = nn.Linear(channels, channels, bias=False)
        self.q_cur = nn.Linear(channels, channels, bias=False)
        
        #  ()
        if sr_ratio > 1:
            self.sr_vib = nn.Conv1d(channels, channels, kernel_size=sr_ratio, stride=sr_ratio)
            self.sr_cur = nn.Conv1d(channels, channels, kernel_size=sr_ratio, stride=sr_ratio)
            self.norm_sr_vib = nn.LayerNorm(channels)
            self.norm_sr_cur = nn.LayerNorm(channels)
            
        # K, V
        self.kv_vib = nn.Linear(channels, channels * 2, bias=False)
        self.kv_cur = nn.Linear(channels, channels * 2, bias=False)

        # 
        self.proj_vib = nn.Linear(channels, channels)
        self.proj_cur = nn.Linear(channels, channels)
        
        # 
        self.norm_res_vib = nn.LayerNorm(channels)
        self.norm_res_cur = nn.LayerNorm(channels)
        
        # 
        self.fusion_conv = nn.Sequential(
            nn.Conv1d(channels * 2, channels, kernel_size=1, bias=False),
            nn.BatchNorm1d(channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, vib_feat, cur_feat):
        """
        
        
        Args:
            vib_feat:  (B, C, T)
            cur_feat:  (B, C, T)
            
        Returns:
            fused_output:  (B, C, T)
        """
        B, C, T = vib_feat.shape
        
        #  (B, T, C)
        vib_feat_permuted = vib_feat.permute(0, 2, 1)
        cur_feat_permuted = cur_feat.permute(0, 2, 1)

        # === Query ===
        q_vib = self.q_vib(vib_feat_permuted)  # (B, T, C)
        q_cur = self.q_cur(cur_feat_permuted)  # (B, T, C)

        # ===  () ===
        if self.sr_ratio > 1:
            # 
            vib_sr = self.sr_vib(vib_feat)  # (B, C, T/sr_ratio)
            cur_sr = self.sr_cur(cur_feat)  # (B, C, T/sr_ratio)
            
            vib_sr = self.norm_sr_vib(vib_sr.permute(0, 2, 1))  # (B, T/sr_ratio, C)
            cur_sr = self.norm_sr_cur(cur_sr.permute(0, 2, 1))  # (B, T/sr_ratio, C)
        else:
            vib_sr = vib_feat_permuted
            cur_sr = cur_feat_permuted

        # === KeyValue ===
        kv_vib = self.kv_vib(vib_sr)  # (B, T', 2C)
        kv_cur = self.kv_cur(cur_sr)  # (B, T', 2C)
        
        k_vib, v_vib = kv_vib.chunk(2, dim=-1)  # (B, T', C)
        k_cur, v_cur = kv_cur.chunk(2, dim=-1)  # (B, T', C)

        # ===  ===
        # 
        updated_vib = self._cross_attention(q_vib, k_cur, v_cur)
        
        #   
        updated_cur = self._cross_attention(q_cur, k_vib, v_vib)

        # ===  ===
        updated_vib = self.proj_vib(updated_vib)
        updated_cur = self.proj_cur(updated_cur)

        # ===  ===
        enhanced_vib = self.norm_res_vib(vib_feat_permuted + updated_vib)
        enhanced_cur = self.norm_res_cur(cur_feat_permuted + updated_cur)

        #  (B, C, T)
        enhanced_vib = enhanced_vib.permute(0, 2, 1)
        enhanced_cur = enhanced_cur.permute(0, 2, 1)

        # ===  ===
        fused_cat = torch.cat([enhanced_vib, enhanced_cur], dim=1)  # (B, 2C, T)
        fused_output = self.fusion_conv(fused_cat)  # (B, C, T)

        return fused_output

    def _cross_attention(self, q, k, v):
        """
        
        
        Args:
            q: Query (B, T_q, C)
            k: Key (B, T_k, C)  
            v: Value (B, T_k, C)
            
        Returns:
            output:  (B, T_q, C)
        """
        B, T_q, C = q.shape
        T_k = k.shape[1]
        
        # 
        q = q.reshape(B, T_q, self.num_heads, self.head_dim).permute(0, 2, 1, 3)  # (B, H, T_q, D)
        k = k.reshape(B, T_k, self.num_heads, self.head_dim).permute(0, 2, 1, 3)  # (B, H, T_k, D)
        v = v.reshape(B, T_k, self.num_heads, self.head_dim).permute(0, 2, 1, 3)  # (B, H, T_k, D)
        
        # 
        attn_scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale  # (B, H, T_q, T_k)
        attn_weights = torch.softmax(attn_scores, dim=-1)
        #
        self.last_attn_weights = attn_weights.mean(dim=1).detach().cpu()
        # 
        attn_output = torch.matmul(attn_weights, v)  # (B, H, T_q, D)
        # 
        attn_output = attn_output.permute(0, 2, 1, 3).reshape(B, T_q, C)  # (B, T_q, C)
        
        return attn_output


if __name__ == '__main__':
    # 
    ffm_module = FFM_1D(channels=128, num_heads=8, sr_ratio=2)
    vib_input = torch.randn(4, 128, 256)
    cur_input = torch.randn(4, 128, 256)
    
    fused_sequence = ffm_module(vib_input, cur_input)
    
    print("FFM Module Test:")
    print(f"Input shape (each): {vib_input.shape}")
    print(f"Output shape (fused): {fused_sequence.shape}")
    print(f"Number of heads: {ffm_module.num_heads}")
    print(f"SR ratio: {ffm_module.sr_ratio}")
    
    assert fused_sequence.shape == (4, 128, 256)
    print("✅ Test passed.")
    