#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use 
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#

import torch
import torch.nn.functional as F
from torch.autograd import Variable
from math import exp
import lpips
from utils.opt_flags import OPT_FUSED_TAIL, OPT_CPP_AUTOGRAD

try:
    from scene import _fused_hexplane as _fused_hexplane_ext
except ImportError:
    _fused_hexplane_ext = None


class _FusedL1LossFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, pred, target):
        pred_c = pred if pred.is_contiguous() else pred.contiguous()
        target_c = target if target.is_contiguous() else target.contiguous()
        out = _fused_hexplane_ext.fused_l1_loss_fwd(pred_c, target_c)
        ctx.save_for_backward(pred_c, target_c)
        return out

    @staticmethod
    def backward(ctx, grad_out):
        pred_c, target_c = ctx.saved_tensors
        go = grad_out if grad_out.is_contiguous() else grad_out.contiguous()
        grad_pred = _fused_hexplane_ext.fused_l1_loss_bwd(go, pred_c, target_c)
        return grad_pred, None


def lpips_loss(img1, img2, lpips_model):
    loss = lpips_model(img1,img2)
    return loss.mean()
def l1_loss(network_output, gt):
    if (
        OPT_FUSED_TAIL
        and _fused_hexplane_ext is not None
        and network_output.is_cuda
        and gt.is_cuda
        and network_output.dtype == torch.float32
        and gt.dtype == torch.float32
        and network_output.shape == gt.shape
        and not gt.requires_grad
    ):
        if OPT_CPP_AUTOGRAD:
            return _fused_hexplane_ext.fused_l1_loss_autograd(network_output, gt)
        return _FusedL1LossFn.apply(network_output, gt)
    return torch.abs((network_output - gt)).mean()

def l2_loss(network_output, gt):
    return ((network_output - gt) ** 2).mean()

def gaussian(window_size, sigma):
    gauss = torch.Tensor([exp(-(x - window_size // 2) ** 2 / float(2 * sigma ** 2)) for x in range(window_size)])
    return gauss / gauss.sum()

def create_window(window_size, channel):
    _1D_window = gaussian(window_size, 1.5).unsqueeze(1)
    _2D_window = _1D_window.mm(_1D_window.t()).float().unsqueeze(0).unsqueeze(0)
    window = Variable(_2D_window.expand(channel, 1, window_size, window_size).contiguous())
    return window

def ssim(img1, img2, window_size=11, size_average=True):
    channel = img1.size(-3)
    window = create_window(window_size, channel)

    if img1.is_cuda:
        window = window.cuda(img1.get_device())
    window = window.type_as(img1)

    return _ssim(img1, img2, window, window_size, channel, size_average)

def _ssim(img1, img2, window, window_size, channel, size_average=True):
    mu1 = F.conv2d(img1, window, padding=window_size // 2, groups=channel)
    mu2 = F.conv2d(img2, window, padding=window_size // 2, groups=channel)

    mu1_sq = mu1.pow(2)
    mu2_sq = mu2.pow(2)
    mu1_mu2 = mu1 * mu2

    sigma1_sq = F.conv2d(img1 * img1, window, padding=window_size // 2, groups=channel) - mu1_sq
    sigma2_sq = F.conv2d(img2 * img2, window, padding=window_size // 2, groups=channel) - mu2_sq
    sigma12 = F.conv2d(img1 * img2, window, padding=window_size // 2, groups=channel) - mu1_mu2

    C1 = 0.01 ** 2
    C2 = 0.03 ** 2

    ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / ((mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2))

    if size_average:
        return ssim_map.mean()
    else:
        return ssim_map.mean(1).mean(1).mean(1)

