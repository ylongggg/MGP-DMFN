#!/usr/bin/python
# -*- coding:utf-8 -*-
"""
DSBNCNN
DAGCN_features
"""
from torch import nn
import warnings
from models.DSBN import DSBN1d


class CNN_DSBN(nn.Module):
    """
    DSBNCNN
    
    Args:
        pretrained:  ()
        in_channel: 1 ()
        out_channel: 256
        use_dsbn: 
        num_domains: 2 (+)
    """
    def __init__(self, pretrained=False, in_channel=1, out_channel=256, use_dsbn=False, num_domains=2):
        super(CNN_DSBN, self).__init__()
        if pretrained:
            warnings.warn("Pretrained model is not available")
        
        self.use_dsbn = use_dsbn
        self.num_domains = num_domains
        
        # 
        if use_dsbn:
            BNClass = lambda channels: DSBN1d(channels, num_domains=num_domains)
        else:
            BNClass = nn.BatchNorm1d
        
        # Layer 1: Conv1d(in_channel, 16) + BN + ReLU
        self.layer1 = nn.Sequential(
            nn.Conv1d(in_channel, 16, kernel_size=15),
            BNClass(16),
            nn.ReLU(inplace=True)
        )
        
        # Layer 2: Conv1d(16, 32) + BN + ReLU + MaxPool1d
        self.layer2 = nn.Sequential(
            nn.Conv1d(16, 32, kernel_size=3),
            BNClass(32),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=2, stride=2)
        )
        
        # Layer 3: Conv1d(32, 64) + BN + ReLU
        self.layer3 = nn.Sequential(
            nn.Conv1d(32, 64, kernel_size=3),
            BNClass(64),
            nn.ReLU(inplace=True)
        )
        
        # Layer 4: Conv1d(64, 128) + BN + ReLU + AdaptiveMaxPool1d
        self.layer4 = nn.Sequential(
            nn.Conv1d(64, 128, kernel_size=3),
            BNClass(128),
            nn.ReLU(inplace=True),
            nn.AdaptiveMaxPool1d(4)
        )
        
        # Layer 5: Linear(128*4, 256) + ReLU + Dropout
        self.layer5 = nn.Sequential(
            nn.Linear(128 * 4, out_channel),
            nn.ReLU(inplace=True),
            nn.Dropout()
        )

    def forward(self, x, domain_label=None):
        """
        
        
        Args:
            x:  (Batch, Channels, Length)
            domain_label:  (Batch,)use_dsbn=True
        
        Returns:
             (Batch, 256)
        """
        # DSBNdomain_labelBatchNorm
        if self.use_dsbn:
            if domain_label is None:
                raise ValueError("domain_label is required when use_dsbn=True")
            
            # Layer 1
            x = self.layer1[0](x)  # Conv1d
            x = self.layer1[1](x, domain_label)  # DSBN1d
            x = self.layer1[2](x)  # ReLU
            
            # Layer 2
            x = self.layer2[0](x)  # Conv1d
            x = self.layer2[1](x, domain_label)  # DSBN1d
            x = self.layer2[2](x)  # ReLU
            x = self.layer2[3](x)  # MaxPool1d
            
            # Layer 3
            x = self.layer3[0](x)  # Conv1d
            x = self.layer3[1](x, domain_label)  # DSBN1d
            x = self.layer3[2](x)  # ReLU
            
            # Layer 4
            x = self.layer4[0](x)  # Conv1d
            x = self.layer4[1](x, domain_label)  # DSBN1d
            x = self.layer4[2](x)  # ReLU
            x = self.layer4[3](x)  # AdaptiveMaxPool1d
            
            # Layer 5 (domain_label)
            x = x.view(x.size(0), -1)
            x = self.layer5(x)
        else:
            # BatchNormSequential
            x = self.layer1(x)
            x = self.layer2(x)
            x = self.layer3(x)
            x = self.layer4(x)
            x = x.view(x.size(0), -1)
            x = self.layer5(x)
        
        return x


if __name__ == "__main__":
    import torch
    
    # BatchNorm
    print("=" * 60)
    print("1: BatchNorm (use_dsbn=False)")
    print("=" * 60)
    model_std = CNN_DSBN(in_channel=1, use_dsbn=False)
    x = torch.randn(8, 1, 1024)  # (Batch=8, Channel=1, Length=1024)
    output = model_std(x)
    print(f": {x.shape}")
    print(f": {output.shape}")
    print(f"✓ \n")
    
    # DSBN
    print("=" * 60)
    print("2: DSBN (use_dsbn=True, num_domains=2)")
    print("=" * 60)
    model_dsbn = CNN_DSBN(in_channel=1, use_dsbn=True, num_domains=2)
    domain_label = torch.tensor([0, 0, 0, 0, 1, 1, 1, 1])  # 44
    output = model_dsbn(x, domain_label=domain_label)
    print(f": {x.shape}")
    print(f": {domain_label.tolist()}")
    print(f": {output.shape}")
    print(f"✓ DSBN\n")
    
    #  (PU1/SEU1)
    print("=" * 60)
    print("3:  (in_channel=1)")
    print("=" * 60)
    model_single = CNN_DSBN(in_channel=1, use_dsbn=True, num_domains=2)
    x_single = torch.randn(16, 1, 2048)
    domain_label_single = torch.tensor([0]*8 + [1]*8)
    output = model_single(x_single, domain_label=domain_label_single)
    print(f": {x_single.shape}")
    print(f": {output.shape}")
    print(f"✓ \n")
    
    print("=" * 60)
    print("! CNN_DSBN")
    print("=" * 60)
