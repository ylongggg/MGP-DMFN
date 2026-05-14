# : models/DSBN.py ()
import torch
import torch.nn as nn

class DSBN1d(nn.Module):
    def __init__(self, num_features, num_domains=2):
        super(DSBN1d, self).__init__()
        self.num_features = num_features
        self.num_domains = num_domains
        self.bns = nn.ModuleList([nn.BatchNorm1d(num_features) for _ in range(num_domains)])

    def forward(self, x, domain_label):
        """
        x:  (Batch, Channels, Length)
        domain_label:  (Batch,)0, 1
        """
        out = torch.zeros_like(x)
        for i in range(self.num_domains):
            # 
            indices = (domain_label == i).nonzero(as_tuple=False).squeeze(-1)
            if len(indices) > 0:
                # 
                out[indices] = self.bns[i](x[indices])
        return out