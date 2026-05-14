# : models/MGA_DMFN_combines.py (Gated-DIFEM )

import torch
import torch.nn as nn

# 
from .FeatureCorrection import FCM_1D
from .FeatureFusion import FFM_1D
from .FineGrainedStream import FocusedFineGrainedStream
from .DSBN import DSBN1d
# from .resnet_extractor import ResNet1D_Extractor 
# class Extractor1DCNN(nn.Module):
#     """
#     :  (Dilated Convolutions) 
#      () 
#     """
#     def __init__(self, in_channels=1, output_channels=128):
#         super().__init__()
#         channels_k3 = 42
#         channels_k5 = 42
#         channels_k7 = output_channels - channels_k3 - channels_k5

#         self.branch_k3 = nn.Sequential(
#             # : 
#             nn.Conv1d(in_channels, channels_k3, kernel_size=3, stride=1, padding=1),
#             DSBN1d(channels_k3), nn.ReLU(), nn.MaxPool1d(kernel_size=2, stride=2),
            
#             # : : 
#             # kernel_size=3, dilation=2 ->  = 3 + (3-1)*(2-1) = 5
#             nn.Conv1d(channels_k3, channels_k3, kernel_size=3, stride=1, 
#                       padding=2, dilation=2), # <--- 
#             DSBN1d(channels_k3), nn.ReLU(), nn.MaxPool1d(kernel_size=2, stride=2)
#         )
        
#         self.branch_k5 = nn.Sequential(
#             # : 
#             nn.Conv1d(in_channels, channels_k5, kernel_size=5, stride=1, padding=2),
#             DSBN1d(channels_k5), nn.ReLU(), nn.MaxPool1d(kernel_size=2, stride=2),
            
#             # : : 
#             # kernel_size=5, dilation=2 ->  = 5 + (5-1)*(2-1) = 9
#             nn.Conv1d(channels_k5, channels_k5, kernel_size=5, stride=1, 
#                       padding=4, dilation=2), # <--- 
#             DSBN1d(channels_k5), nn.ReLU(), nn.MaxPool1d(kernel_size=2, stride=2)
#         )
        
#         self.branch_k7 = nn.Sequential(
#             # : 
#             nn.Conv1d(in_channels, channels_k7, kernel_size=7, stride=1, padding=3),
#             DSBN1d(channels_k7), nn.ReLU(), nn.MaxPool1d(kernel_size=2, stride=2),
            
#             # : : 
#             # kernel_size=7, dilation=2 ->  = 7 + (7-1)*(2-1) = 13
#             nn.Conv1d(channels_k7, channels_k7, kernel_size=7, stride=1, 
#                       padding=6, dilation=2), # <--- 
#             DSBN1d(channels_k7), nn.ReLU(), nn.MaxPool1d(kernel_size=2, stride=2)
#         )
    
#     def _forward_branch(self, branch, x, domain_label):
#         # 
#         x = branch[0](x); x = branch[1](x, domain_label); x = branch[2](x); x = branch[3](x)
#         x = branch[4](x); x = branch[5](x, domain_label); x = branch[6](x); x = branch[7](x)
#         return x

#     def forward(self, x, domain_label):
#         # forward 
#         feat_k3 = self._forward_branch(self.branch_k3, x, domain_label)
#         feat_k5 = self._forward_branch(self.branch_k5, x, domain_label)
#         feat_k7 = self._forward_branch(self.branch_k7, x, domain_label)
#         multi_scale_feat = torch.cat([feat_k3, feat_k5, feat_k7], dim=1)
#         return multi_scale_feat


# class Extractor1DCNN(nn.Module):
#     """
#     :  AvgPool1d  MaxPool1d
#      () 
#     """
#     def __init__(self, in_channels=1, output_channels=128):
#         super().__init__()
#         # 
#         channels_k3 = 42
#         channels_k5 = 42
#         channels_k7 = output_channels - channels_k3 - channels_k5

#         self.branch_k3 = nn.Sequential(
#             nn.Conv1d(in_channels, channels_k3, kernel_size=3, stride=1, padding=1),
#             DSBN1d(channels_k3), nn.ReLU(), 
#             nn.MaxPool1d(kernel_size=2, stride=2), # <---  MaxPool1d
#             nn.Conv1d(channels_k3, channels_k3, kernel_size=3, stride=1, padding=1),
#             DSBN1d(channels_k3), nn.ReLU(), 
#             nn.MaxPool1d(kernel_size=2, stride=2)  # <---  MaxPool1d
#         )
#         self.branch_k5 = nn.Sequential(
#             nn.Conv1d(in_channels, channels_k5, kernel_size=5, stride=1, padding=2),
#             DSBN1d(channels_k5), nn.ReLU(), 
#             nn.MaxPool1d(kernel_size=2, stride=2), # <---  MaxPool1d
#             nn.Conv1d(channels_k5, channels_k5, kernel_size=5, stride=1, padding=2),
#             DSBN1d(channels_k5), nn.ReLU(), 
#             nn.MaxPool1d(kernel_size=2, stride=2)  # <---  MaxPool1d
#         )
#         self.branch_k7 = nn.Sequential(
#             nn.Conv1d(in_channels, channels_k7, kernel_size=7, stride=1, padding=3),
#             DSBN1d(channels_k7), nn.ReLU(), 
#             nn.MaxPool1d(kernel_size=2, stride=2), # <---  MaxPool1d
#             nn.Conv1d(channels_k7, channels_k7, kernel_size=7, stride=1, padding=3),
#             DSBN1d(channels_k7), nn.ReLU(), 
#             nn.MaxPool1d(kernel_size=2, stride=2)  # <---  MaxPool1d
#         )
    
#     def _forward_branch(self, branch, x, domain_label):
#         # 
#         x = branch[0](x); x = branch[1](x, domain_label); x = branch[2](x); x = branch[3](x)
#         x = branch[4](x); x = branch[5](x, domain_label); x = branch[6](x); x = branch[7](x)
#         return x

#     def forward(self, x, domain_label):
#         # forward 
#         feat_k3 = self._forward_branch(self.branch_k3, x, domain_label)
#         feat_k5 = self._forward_branch(self.branch_k5, x, domain_label)
#         feat_k7 = self._forward_branch(self.branch_k7, x, domain_label)
#         multi_scale_feat = torch.cat([feat_k3, feat_k5, feat_k7], dim=1)
#         return multi_scale_feat

class ResidualBlockDSBN(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, padding, stride=1):
        super(ResidualBlockDSBN, self).__init__()
        
        # 
        self.conv1 = nn.Conv1d(in_channels, out_channels, kernel_size=kernel_size, 
                               stride=stride, padding=padding, bias=False)
        self.dsbn1 = DSBN1d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv1d(out_channels, out_channels, kernel_size=kernel_size, 
                               stride=1, padding=padding, bias=False)
        self.dsbn2 = DSBN1d(out_channels)
        
        #  (Shortcut)
        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            # 1x1
            self.shortcut = nn.Sequential(
                nn.Conv1d(in_channels, out_channels, kernel_size=1, 
                          stride=stride, bias=False),
                DSBN1d(out_channels)
            )

    def forward(self, x, domain_label):
        # 
        out = self.conv1(x)
        out = self.dsbn1(out, domain_label)
        out = self.relu(out)
        
        out = self.conv2(out)
        out = self.dsbn2(out, domain_label)
        
        # 
        # : DSBN
        shortcut_out = x
        for layer in self.shortcut:
            if isinstance(layer, DSBN1d):
                shortcut_out = layer(shortcut_out, domain_label)
            else:
                shortcut_out = layer(shortcut_out)

        out += shortcut_out
        out = self.relu(out)
        return out
# --- ---


class Extractor1DCNN(nn.Module):
    """
    :  ResidualBlockDSBN 
    """
    def __init__(self, in_channels=1, output_channels=128):
        super().__init__()
        channels_k3 = 42
        channels_k5 = 42
        channels_k7 = output_channels - channels_k3 - channels_k5

        # --- :  nn.Sequential  ResidualBlockDSBN  ---
        # K3 
        self.k3_block1 = ResidualBlockDSBN(in_channels, channels_k3, kernel_size=3, padding=1)
        self.k3_pool1 = nn.AvgPool1d(kernel_size=2, stride=2)
        self.k3_block2 = ResidualBlockDSBN(channels_k3, channels_k3, kernel_size=3, padding=1)
        self.k3_pool2 = nn.AvgPool1d(kernel_size=2, stride=2)

        # K5 
        self.k5_block1 = ResidualBlockDSBN(in_channels, channels_k5, kernel_size=5, padding=2)
        self.k5_pool1 = nn.AvgPool1d(kernel_size=2, stride=2)
        self.k5_block2 = ResidualBlockDSBN(channels_k5, channels_k5, kernel_size=5, padding=2)
        self.k5_pool2 = nn.AvgPool1d(kernel_size=2, stride=2)

        # K7 
        self.k7_block1 = ResidualBlockDSBN(in_channels, channels_k7, kernel_size=7, padding=3)
        self.k7_pool1 = nn.AvgPool1d(kernel_size=2, stride=2)
        self.k7_block2 = ResidualBlockDSBN(channels_k7, channels_k7, kernel_size=7, padding=3)
        self.k7_pool2 = nn.AvgPool1d(kernel_size=2, stride=2)
        # --- ---

    def forward(self, x, domain_label):
        # --- :  forward  ---
        # K3 
        x_k3 = self.k3_block1(x, domain_label)
        x_k3 = self.k3_pool1(x_k3)
        x_k3 = self.k3_block2(x_k3, domain_label)
        feat_k3 = self.k3_pool2(x_k3)
        
        # K5 
        x_k5 = self.k5_block1(x, domain_label)
        x_k5 = self.k5_pool1(x_k5)
        x_k5 = self.k5_block2(x_k5, domain_label)
        feat_k5 = self.k5_pool2(x_k5)
        
        # K7 
        x_k7 = self.k7_block1(x, domain_label)
        x_k7 = self.k7_pool1(x_k7)
        x_k7 = self.k7_block2(x_k7, domain_label)
        feat_k7 = self.k7_pool2(x_k7)

        multi_scale_feat = torch.cat([feat_k3, feat_k5, feat_k7], dim=1)
        return multi_scale_feat
        # --- ---
# ... ( MGA_DMFN_combines.py

class DIFEM(nn.Module):
    """
     (Gated-DIFEM)
    """
    def __init__(self, channels: int):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool1d(1)
        # MLP
        self.affine_mlp = nn.Sequential(
            nn.Linear(channels, channels // 2),
            nn.ReLU(),
            nn.Linear(channels // 2, channels * 2)
        )
        # Gate MLP
        self.gate_mlp = nn.Sequential(
            nn.Linear(channels, channels // 4),
            nn.ReLU(),
            nn.Linear(channels // 4, 1),
            nn.Sigmoid() # 01
        )

    def forward(self, coarse_seq, fine_seq):
        # 1. 
        style_vector = self.pool(coarse_seq).squeeze(-1)
        
        # 2.  ()
        affine_params = self.affine_mlp(style_vector)
        gamma, beta = affine_params.chunk(2, dim=1)
        gamma = gamma.unsqueeze(-1)
        beta = beta.unsqueeze(-1)
        purified_fine_seq = gamma * fine_seq + beta
        
        # 3. 
        gate_value = self.gate_mlp(style_vector).unsqueeze(-1) # (B, 1, 1)
        
        # 4. 
        # gate_value10
        #enhanced_seq = (1 - gate_value) * fine_seq + gate_value * purified_fine_seq     #
        #enhanced_seq = (1 - gate_value) * coarse_seq + gate_value * purified_fine_seq    #
        blended_seq = (1 - gate_value) * fine_seq + gate_value * purified_fine_seq

        # <--- : 
        enhanced_seq = blended_seq + fine_seq
        return enhanced_seq

class MGA_DMFN(nn.Module):
    def __init__(self, cnn_output_channels=128, num_heads=8, num_segments=4, **kwargs):
        super().__init__()
        self.vib_cnn = Extractor1DCNN(in_channels=1, output_channels=cnn_output_channels)
        self.cur_cnn = Extractor1DCNN(in_channels=1, output_channels=cnn_output_channels)

        # <---  1:  self.coarse_stream_fcm 
        # self.coarse_stream_fcm = FCM_1D(channels=cnn_output_channels) 
        
        self.coarse_stream_ffm = FFM_1D(channels=cnn_output_channels, num_heads=num_heads)
        self.fine_stream = FocusedFineGrainedStream(channels=cnn_output_channels, num_segments=num_segments)
        self.difem = DIFEM(channels=cnn_output_channels)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.__in_features = cnn_output_channels

    def forward(self, x, domain_label_tensor):
        vib_data, cur_data = x[:, 0:1, :], x[:, 1:2, :]
        vib_feat_seq = self.vib_cnn(vib_data, domain_label_tensor)
        cur_feat_seq = self.cur_cnn(cur_data, domain_label_tensor)
        
        # : CNNFFM
        f_coarse_seq = self.coarse_stream_ffm(vib_feat_seq, cur_feat_seq)
        
        # 
        f_fine_seq = self.fine_stream(vib_feat_seq, cur_feat_seq)
        
        # :  DIFEM  ()
        before_difem_vector = self.pool(f_fine_seq).squeeze(-1)
        
        # 
        enhanced_feature_seq = self.difem(f_coarse_seq, f_fine_seq)
        final_feature_vector = self.pool(enhanced_feature_seq).squeeze(-1)
        coarse_attn_weights = self.coarse_stream_ffm.last_attn_weights
        #  squeeze(1)  (Batch, 1, SeqLen)  (Batch, SeqLen)
        fine_attn_weights = self.fine_stream.full_attention_weights.squeeze(1)
        # : 
        return {'before_difem': before_difem_vector, 'final': final_feature_vector
                ,'coarse_attn': coarse_attn_weights,
                'fine_attn': fine_attn_weights}

    def output_num(self):
        return self.__in_features