

import torch
import torch.nn.functional as F
def coral_loss(source, target):
    """
    CORAL (Correlation Alignment Loss)
    """
    d = source.size(1)
    ns, nt = source.size(0), target.size(0)
    if ns < 2 or nt < 2:
        return torch.tensor(0.0).to(source.device)
    tmp_s = torch.ones((1, ns)).to(source.device) @ source
    cs = (torch.transpose(source, 0, 1) @ source - (torch.transpose(tmp_s, 0, 1) @ tmp_s) / ns) / (ns - 1)
    tmp_t = torch.ones((1, nt)).to(target.device) @ target
    ct = (torch.transpose(target, 0, 1) @ target - (torch.transpose(tmp_t, 0, 1) @ tmp_t) / nt) / (nt - 1)
    loss = (cs - ct).pow(2).sum()
    loss = loss / (4 * d * d)
    return loss



def guassian_kernel(source, target, kernel_mul=2.0, kernel_num=5, fix_sigma=None):
    """
    
    """
    n_samples = int(source.size()[0]) + int(target.size()[0])
    total = torch.cat([source, target], dim=0)
    total0 = total.unsqueeze(0).expand(int(total.size(0)), int(total.size(0)), int(total.size(1)))
    total1 = total.unsqueeze(1).expand(int(total.size(0)), int(total.size(0)), int(total.size(1)))
    L2_distance = ((total0 - total1)**2).sum(2)
    if fix_sigma:
        bandwidth = fix_sigma
    else:
        bandwidth = torch.sum(L2_distance.data) / (n_samples**2 - n_samples)
    bandwidth /= kernel_mul ** (kernel_num // 2)
    bandwidth_list = [bandwidth * (kernel_mul**i) for i in range(kernel_num)]
    kernel_val = [torch.exp(-L2_distance / bandwidth_temp) for bandwidth_temp in bandwidth_list]
    return sum(kernel_val)

def DAN(source, target, kernel_mul=2.0, kernel_num=5, fix_sigma=None):
    """
    Mk-MMD (DAN Loss)
    """
    batch_size = int(source.size()[0])
    kernels = guassian_kernel(source, target,
                              kernel_mul=kernel_mul, kernel_num=kernel_num, fix_sigma=fix_sigma)
    XX = kernels[:batch_size, :batch_size]
    YY = kernels[batch_size:, batch_size:]
    XY = kernels[:batch_size, batch_size:]
    YX = kernels[batch_size:, :batch_size]
    loss = torch.mean(XX) + torch.mean(YY) - torch.mean(XY) - torch.mean(YX)
    return loss

def SWD_loss(source, target, num_projections=50, n_projections=None):
    """
    Wasserstein (Sliced Wasserstein Distance, SWD)
    
    
    Args:
        source (torch.Tensor):  (Batch_size_source, Feature_dim)
        target (torch.Tensor):  (Batch_size_target, Feature_dim)
        num_projections (int): （）
        n_projections (int): ， num_projections 
    
    Returns:
        torch.Tensor: SWD 
    """
    
    if n_projections is not None:
        num_projections = n_projections
    if source.size(0) == 0 or target.size(0) == 0:
        return torch.tensor(0.0).to(source.device)
        
    feature_dim = source.size(1)
    device = source.device

    
    
    projections = torch.randn(feature_dim, num_projections, device=device)
    projections = projections / torch.norm(projections, dim=0, keepdim=True) 

    
    # (B_s, D) @ (D, N_proj) -> (B_s, N_proj)
    source_projected = torch.matmul(source, projections)
    # (B_t, D) @ (D, N_proj) -> (B_t, N_proj)
    target_projected = torch.matmul(target, projections)

    
    
    # (B_s, N_proj) -> (B_s, N_proj)
    source_sorted, _ = torch.sort(source_projected, dim=0)
    # (B_t, N_proj) -> (B_t, N_proj)
    target_sorted, _ = torch.sort(target_projected, dim=0)

    
    
    bs_s, bs_t = source_sorted.size(0), target_sorted.size(0)
    if bs_s != bs_t:
        if bs_s > bs_t:
            
            target_sorted = F.interpolate(target_sorted.unsqueeze(0).permute(0, 2, 1), 
                                          size=bs_s, mode='linear', align_corners=False)
            target_sorted = target_sorted.permute(0, 2, 1).squeeze(0)
        else:
            
            source_sorted = F.interpolate(source_sorted.unsqueeze(0).permute(0, 2, 1), 
                                          size=bs_t, mode='linear', align_corners=False)
            source_sorted = source_sorted.permute(0, 2, 1).squeeze(0)

    
    # (B, N_proj)
    distance = torch.pow(source_sorted - target_sorted, 2)
    
    
    return torch.mean(torch.sum(distance, dim=0))


sliced_wasserstein_distance = SWD_loss