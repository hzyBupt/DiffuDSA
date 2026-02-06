import torch
import math
import time
from medpy import metric
import numpy as np
import torch.nn.functional as F
from pytorch_msssim import ssim 
np.bool = np.bool_


def calculate_psnr(img1, img2):
    # img1: img
    # img2: gt
    # img1 and img2 have range [0, 255]
    img1 = img1.astype(np.float64)
    img2 = img2.astype(np.float64)
    
    mse = np.mean((img1 - img2)**2)
    psnr = 20 * math.log10(255.0 / math.sqrt(mse))

    return psnr


def noise_estimation_loss(model,
                          x0: torch.Tensor,
                          t: torch.LongTensor,
                          e: torch.Tensor,
                          b: torch.Tensor, keepdim=False):
    # a: a_T in DDIM
    # 1-a: 1-a_T in DDIM 
    a = (1-b).cumprod(dim=0).index_select(0, t).view(-1, 1, 1, 1)
    # X_T
    x = x0 * a.sqrt() + e * (1.0 - a).sqrt()
    output = model(x, t.float())
    if keepdim:
        return (e - output).square().sum(dim=(1, 2, 3))
    else:
        return (e - output).square().sum(dim=(1, 2, 3)).mean(dim=0)



def sr_noise_estimation_loss(model,
                          x_bw: torch.Tensor,
                          x_md: torch.Tensor,
                          x_fw: torch.Tensor,
                          t: torch.LongTensor,
                          e: torch.Tensor,
                          b: torch.Tensor, keepdim=False):
    # a: a_T in DDIM
    # 1-a: 1-a_T in DDIM 
    a = (1-b).cumprod(dim=0).index_select(0, t).view(-1, 1, 1, 1)
    # X_T
    x = x_md * a.sqrt() + e * (1.0 - a).sqrt()

    output = model(torch.cat([x_bw, x_fw, x], dim=1), t.float())
    if keepdim:
        return (e - output).square().sum(dim=(1, 2, 3))
    else:
        return (e - output).square().sum(dim=(1, 2, 3)).mean(dim=0)
    
def sg_noise_estimation_loss(model,
                          x_img: torch.Tensor,
                          x_gt: torch.Tensor,
                          t: torch.LongTensor,
                          e: torch.Tensor,
                          b: torch.Tensor, keepdim=False):
    # a: a_T in DDIM
    # 1-a: 1-a_T in DDIM 
    a = (1-b).cumprod(dim=0).index_select(0, t).view(-1, 1, 1, 1)
    # X_T
    x = x_gt * a.sqrt() + e * (1.0 - a).sqrt()
    output = model(torch.cat([x_img, x], dim=1), t.float())

    if keepdim:
        return (e - output).square().sum(dim=(1, 2, 3))
    else:
        return (e - output).square().sum(dim=(1, 2, 3)).mean(dim=0)

def sg_noise_estimation_loss_v2(
    model,
    x_img: torch.Tensor,
    x_gt: torch.Tensor,
    mask: torch.Tensor, 
    t: torch.LongTensor,  # [B, 1, H, W] 二值血管 mask   
    e: torch.Tensor,
    b: torch.Tensor,
    keepdim=False,
    lambda_foreground=15.0,   # 前景权重（主导）
    lambda_background=0.1,    # 背景权重（弱化）
    lambda_ssim=1.0,          # 前景 SSIM 权重
    eps=1e-8
):
    """
    扩散去噪损失（前景主导 + 前景 SSIM）
    - 前景/背景加权 MSE
    - 前景 mask 区域 SSIM
    """

    # Step 1: 合成 xt
    a = (1 - b).cumprod(dim=0).index_select(0, t).view(-1, 1, 1, 1)
    x = x_gt * a.sqrt() + e * (1.0 - a).sqrt()

    # Step 2: 模型预测噪声
    output = model(torch.cat([x_img, x], dim=1), t.float())

    # Step 3: 基础 L2 损失
    loss_l2 = (e - output).square()  # [B, C, H, W]

    # Step 4: 前景 / 背景分开加权 MSE
    if mask.shape[-2:] != loss_l2.shape[-2:]:
        mask_resized = F.interpolate(mask, size=loss_l2.shape[-2:], mode='nearest')
    else:
        mask_resized = mask

    fg_mask = mask_resized
    bg_mask = 1.0 - mask_resized

    # 前景 MSE
    loss_fg = (loss_l2 * fg_mask).sum(dim=(1,2,3)) / (fg_mask.sum(dim=(1,2,3)) + eps)
    # 背景 MSE
    loss_bg = (loss_l2 * bg_mask).sum(dim=(1,2,3)) / (bg_mask.sum(dim=(1,2,3)) + eps)
    # 总 MSE
    loss_mse = (lambda_foreground * loss_fg + lambda_background * loss_bg).mean()

    # Step 5: 前景 SSIM（结构一致性）
    if lambda_ssim > 0:
        pred_fg = output * fg_mask
        target_fg = e * fg_mask
        valid_mask = fg_mask.sum(dim=(1,2,3)) > 0
        if valid_mask.any():
            ssim_values = ssim(
                pred_fg[valid_mask], 
                target_fg[valid_mask], 
                data_range=1.0, 
                size_average=False
            )
            loss_ssim = lambda_ssim * ssim_values.mean()
        else:
            loss_ssim = torch.tensor(0.0, device=x.device)
    else:
        loss_ssim = torch.tensor(0.0, device=x.device)

    # Step 6: 总损失
    total_loss = loss_mse + loss_ssim

    if keepdim:
        return total_loss, loss_mse.detach(), loss_fg.detach(), loss_bg.detach(), loss_ssim.detach()
    else:
        return total_loss


def sg_noise_estimation_loss_v3(model,
                             x_img: torch.Tensor,
                             x_gt: torch.Tensor,
                             seg_mask: torch.Tensor,
                             t: torch.LongTensor,
                             e: torch.Tensor,
                             b: torch.Tensor,
                             keepdim=False):
    """
    x_img: 带伪影图像
    x_gt: 干净图像
    t: 时间步
    e: 噪声
    b: beta schedule
    seg_mask: 引导 mask，[B,1,H,W]
    """
    a = (1-b).cumprod(dim=0).index_select(0, t).view(-1, 1, 1, 1)
    x = x_gt * a.sqrt() + e * (1.0 - a).sqrt()

    output = model(torch.cat([x_img, x], dim=1), t.float(), mask=seg_mask)

    mse_map = (e - output).square()  # [B,C,H,W]

    if keepdim:
        return mse_map.sum(dim=(1,2,3))
    else:
        return mse_map.sum(dim=(1,2,3)).mean(dim=0)

def sg_noise_estimation_loss_vessel(model,
                                       x_img: torch.Tensor,
                                       x_gt: torch.Tensor,
                                       x_mask: torch.Tensor,
                                       x_mask2: torch.Tensor, #true mask
                                       t: torch.LongTensor,
                                       e: torch.Tensor,
                                       b: torch.Tensor,
                                       lambda_vessel: float = 0.7,
                                       lambda_global: float = 0.3,
                                       keepdim: bool = False):
    """
    改进版：对 mask 面积归一化，强化血管梯度信号；
    同时对最终 loss 做数值放大，提升收敛可见性。
    """
    a = (1 - b).cumprod(dim=0).index_select(0, t).view(-1, 1, 1, 1)
    x = x_gt * a.sqrt() + e * (1.0 - a).sqrt()
    output = model(torch.cat([x_img, x], dim=1), t.float(), mask=x_mask)

    diff = (e - output) ** 2
    mask_ratio = x_mask2.mean().clamp(min=1e-4)  # 避免 mask 面积太小·
    vessel_loss = (diff * x_mask2).mean() / mask_ratio  # 放大血管区域
    global_loss = diff.mean()

    total_loss = lambda_vessel * vessel_loss + lambda_global * global_loss
    total_loss = total_loss * 1000  # 放大尺度方便观察，不影响梯度方向

    return total_loss.view(-1) if keepdim else total_loss   

loss_registry = {
    'simple': noise_estimation_loss,
    'sr': sr_noise_estimation_loss,
    'sg': sg_noise_estimation_loss_v3,
    'vessel_guided': sg_noise_estimation_loss_vessel
}