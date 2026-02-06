import torch
import torch.nn as nn
import torch.nn.functional as F
import pywt
import os
import matplotlib.pyplot as plt
import numpy as np
from .wtconv2d import WTConv2d  # 你已有

# -------------------- 工具 --------------------
def get_timestep_embedding(timesteps, embedding_dim):
    import math
    half_dim = embedding_dim // 2
    emb = math.log(10000) / (half_dim - 1)
    emb = torch.exp(torch.arange(half_dim, dtype=torch.float32, device=timesteps.device) * -emb)
    emb = timesteps.float()[:, None] * emb[None, :]
    emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=1)
    if embedding_dim % 2 == 1:
        emb = F.pad(emb, (0, 1, 0, 0))
    return emb

def nonlinearity(x):  # swish
    return x * torch.sigmoid(x)

def Normalize(ch):
    # 自适应选择可整除的 GroupNorm 组数，避免报错
    g = 32
    while ch % g != 0 and g > 1:
        g //= 2
    g = max(1, g)
    return nn.GroupNorm(g, ch, eps=1e-6, affine=True)

# -------------------- 条件编码（mask -> 多尺度） --------------------
class ConditionEncoder(nn.Module):
    """
    把单通道 mask 编成与主干每层对齐的通道数： base_ch * ch_mult[i]
    分辨率按层次平均池化（最后一层不再池化）
    """
    def __init__(self, in_ch=1, base_ch=64, ch_mult=(1,2,4,8,8,8)):
        super().__init__()
        self.blocks, self.pools = nn.ModuleList(), nn.ModuleList()
        ch_in = in_ch
        for i, m in enumerate(ch_mult):
            ch_out = base_ch * m
            self.blocks.append(nn.Sequential(
                nn.Conv2d(ch_in, ch_out, 3, 1, 1),
                nn.GroupNorm(8, ch_out),
                nn.SiLU()
            ))
            ch_in = ch_out
            self.pools.append(nn.AvgPool2d(2))
        if len(self.pools) > 0:
            self.pools = self.pools[:-1]

    def forward(self, x):
        feats = []
        for i, blk in enumerate(self.blocks):
            x = blk(x)
            feats.append(x)
            if i < len(self.pools):
                x = self.pools[i](x)
        return feats

# -------------------- 轻量残差块（DW 可分离卷积 + 1x1） --------------------
class DWSeparableConv(nn.Module):
    def __init__(self, in_ch, out_ch, k=3, s=1, p=1):
        super().__init__()
        self.dw = nn.Conv2d(in_ch, in_ch, k, s, p, groups=in_ch, bias=False)
        self.pw = nn.Conv2d(in_ch, out_ch, 1, 1, 0, bias=True)
    def forward(self, x):
        return self.pw(self.dw(x))

class ResnetBlockLite(nn.Module):
    """
    支持 time-embedding + 条件 FiLM 调制（可选）
    结构：GN -> SiLU -> DWConv -> (time + cond) -> GN -> SiLU -> PWConv
    """
    def __init__(self, *, in_channels, out_channels=None, dropout, temb_channels=256):
        super().__init__()
        out_channels = out_channels or in_channels
        self.in_ch, self.out_ch = in_channels, out_channels

        self.norm1 = Normalize(in_channels)
        self.conv1 = DWSeparableConv(in_channels, out_channels, k=3, s=1, p=1)

        self.temb_proj = nn.Linear(temb_channels, out_channels) if temb_channels > 0 else None
        # 条件调制：gamma/beta 由 cond 提供（见 CondFiLM）
        self.norm2 = Normalize(out_channels)
        self.dropout = nn.Dropout(dropout)
        self.conv2 = DWSeparableConv(out_channels, out_channels, k=3, s=1, p=1)

        self.skip = (nn.Conv2d(in_channels, out_channels, 1) 
                     if in_channels != out_channels else nn.Identity())

    def forward(self, x, temb=None, cond_gamma=None, cond_beta=None):
        h = self.conv1(nonlinearity(self.norm1(x)))

        if self.temb_proj is not None and temb is not None:
            h = h + self.temb_proj(nonlinearity(temb))[:, :, None, None]

        # 条件 FiLM：y = (1 + gamma) * y + beta
        if cond_gamma is not None:
            h = h * (1.0 + cond_gamma)
        if cond_beta is not None:
            h = h + cond_beta

        h = self.conv2(self.dropout(nonlinearity(self.norm2(h))))
        return self.skip(x) + h

# -------------------- 条件调制头（把 cond_feat -> gamma/beta） --------------------
class CondFiLM(nn.Module):
    """
    接收与主干同 H×W 的条件特征 cond（来自 ConditionEncoder 对应层），
    通过 1×1 -> GN -> SiLU -> GAP -> Linear 生成 [gamma, beta]（B, 2*C, 1, 1）
    """
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.pre = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 1, 1, 0),
            Normalize(out_ch),
            nn.SiLU(),
        )
        self.to_scale_shift = nn.Linear(out_ch, 2 * out_ch)

    def forward(self, cond):
        # cond: [B, C_in, H, W]  -> proj 到 out_ch
        c = self.pre(cond)                          # [B, C, H, W]
        g = F.adaptive_avg_pool2d(c, 1).squeeze(-1).squeeze(-1)  # [B, C]
        s = self.to_scale_shift(g)                  # [B, 2C]
        gamma, beta = s.chunk(2, dim=1)
        gamma = gamma[:, :, None, None]
        beta  = beta[:, :, None, None]
        return gamma, beta

# -------------------- 采样层 --------------------
class Upsample(nn.Module):
    def __init__(self, ch, with_conv):
        super().__init__()
        self.with_conv = with_conv
        self.conv = nn.Conv2d(ch, ch, 3, 1, 1) if with_conv else None
    def forward(self, x):
        x = F.interpolate(x, scale_factor=2, mode='nearest')
        return self.conv(x) if self.with_conv else x

class Downsample(nn.Module):
    def __init__(self, ch, with_conv):
        super().__init__()
        self.with_conv = with_conv
        self.conv = nn.Conv2d(ch, ch, 3, 2, 0) if with_conv else None
    def forward(self, x):
        if self.with_conv:
            x = F.pad(x, (0, 1, 0, 1))
            x = self.conv(x)
        else:
            x = F.avg_pool2d(x, 2, 2)
        return x

# -------------------- 轻量 U-Net 主干 --------------------
class HybridModel_CrossMask(nn.Module):
    """
    显存友好版本：
      - 去 CrossAttention，用 CondFiLM 做逐层调制
      - WTConv 只在 mid 放 1 次，且做瓶颈
      - 每层只存 1 个 skip；concat 前先把 skip 压缩到目标通道
      - Depthwise Separable ResBlock
    """
    def __init__(self, config):
        super().__init__()
        ch, out_ch, ch_mult = config.model.ch, config.model.out_ch, tuple(config.model.ch_mult)
        num_res_blocks   = config.model.num_res_blocks
        dropout          = config.model.dropout
        in_channels      = config.model.in_channels
        resolution       = config.data.image_size
        resamp_with_conv = config.model.resamp_with_conv

        # 时间嵌入
        self.temb_ch = ch * 4
        self.temb = nn.ModuleList([nn.Linear(ch, self.temb_ch),
                                   nn.Linear(self.temb_ch, self.temb_ch)])

        # 条件编码（mask）
        self.cond_encoder = ConditionEncoder(in_ch=1, base_ch=ch, ch_mult=ch_mult)

        # 输入
        self.conv_in = nn.Conv2d(in_channels, ch, 3, 1, 1)

        # -------- Down path（每层只保留“本层最后一个block输出”做 skip）---------
        self.down = nn.ModuleList()
        self.film = nn.ModuleList()   # 每层一个 FiLM，把 cond_feat -> gamma/beta
        curr_res = resolution
        block_in = ch

        for i, mult in enumerate(ch_mult):
            block_out = ch * mult
            blocks = nn.ModuleList([
                ResnetBlockLite(in_channels=block_in if j == 0 else block_out,
                                out_channels=block_out,
                                temb_channels=self.temb_ch,
                                dropout=dropout)
                for j in range(num_res_blocks)
            ])
            down = nn.Module()
            down.block = blocks
            if i != len(ch_mult) - 1:
                down.downsample = Downsample(block_out, resamp_with_conv)
                curr_res //= 2
            self.down.append(down)

            # 条件调制头：cond_feat(C_in=block_out) -> gamma/beta(C=block_out)
            self.film.append(CondFiLM(in_ch=block_out, out_ch=block_out))
            block_in = block_out

        # -------- Mid（WTConv 瓶颈，只 1 次）---------
        self.mid_block1 = ResnetBlockLite(in_channels=block_in, out_channels=block_in,
                                          temb_channels=self.temb_ch, dropout=dropout)

        # 瓶颈：先降通道再 WTConv 再升回
        mid_bottleneck = max(ch, block_in // 2)
        self.mid_reduce = nn.Conv2d(block_in, mid_bottleneck, 1)
        self.mid_wt     = WTConv2d(mid_bottleneck, mid_bottleneck, kernel_size=3, wt_levels=2)
        self.mid_expand = nn.Conv2d(mid_bottleneck, block_in, 1)

        self.mid_block2 = ResnetBlockLite(in_channels=block_in, out_channels=block_in,
                                          temb_channels=self.temb_ch, dropout=dropout)

        # -------- Up path（每层只用 1 次 skip；先 1×1 压缩 skip 再 concat）---------
        self.up = nn.ModuleList()
        for i, mult in reversed(list(enumerate(ch_mult))):
            block_out = ch * mult

            up = nn.Module()
            # 把 skip 压到 block_in（当前 h）的通道数，降低 concat 后通道爆炸
            up.skip_proj = nn.Conv2d(block_out, block_in, 1)

            # 两个块：第一个吃 concat 后的通道（block_in + block_in），第二个输出到 block_out
            up.block0 = ResnetBlockLite(in_channels=block_in + block_in, out_channels=block_in,
                                        temb_channels=self.temb_ch, dropout=dropout)
            up.block1 = ResnetBlockLite(in_channels=block_in, out_channels=block_out,
                                        temb_channels=self.temb_ch, dropout=dropout)

            if i != 0:
                up.upsample = Upsample(block_out, resamp_with_conv)

            self.up.append(up)
            block_in = block_out

        self.norm_out = Normalize(block_in)
        self.conv_out = nn.Conv2d(block_in, out_ch, 3, 1, 1)

        # 记录参数
        self.num_resolutions = len(ch_mult)
        self.num_res_blocks  = num_res_blocks

    # -------------------- forward --------------------
    # def forward(self, x, t, mask=None):
    #     # time embedding
    #     temb = get_timestep_embedding(t, self.temb_ch // 4)
    #     for layer in self.temb:
    #         temb = nonlinearity(layer(temb))

    #     # 条件特征
    #     cond_feats = self.cond_encoder(mask) if mask is not None else [None] * self.num_resolutions

    #     # Down：每层只保留“最后一个 block 输出”作为 skip
    #     h = self.conv_in(x)
    #     skips = []
    #     for i in range(self.num_resolutions):
    #         for j, blk in enumerate(self.down[i].block):
    #             # 逐层 FiLM
    #             gamma = beta = None
    #             if cond_feats[i] is not None:
    #                 gamma, beta = self.film[i](cond_feats[i])
    #             h = blk(h, temb, cond_gamma=gamma, cond_beta=beta)
    #         skips.append(h)  # 只存本层最后输出
    #         if hasattr(self.down[i], "downsample"):
    #             h = self.down[i].downsample(h)

    #     # Mid
    #     h = self.mid_block1(h, temb)
    #     # WTConv 瓶颈
    #     h = self.mid_reduce(h)
    #     h = self.mid_wt(h)
    #     h = self.mid_expand(h)
    #     h = self.mid_block2(h, temb)

    #     # Up：每层只用 1 个 skip
    #     for i in range(self.num_resolutions):
    #         up = self.up[i]
    #         skip = skips.pop()
    #         # 对齐 & 压缩 skip 通道
    #         s = up.skip_proj(skip)
    #         # concat 后先用 block0 回到 block_in，再 block1 输出到该层目标通道
    #         h = up.block0(torch.cat([h, s], dim=1), temb)
    #         h = up.block1(h, temb)
    #         if hasattr(up, "upsample"):
    #             h = up.upsample(h)

    #     h = nonlinearity(self.norm_out(h))
    #     return self.conv_out(h)

    def forward(self, x, t, mask=None, save_wt=False, save_dir="wt_features"):

        temb = get_timestep_embedding(t, self.temb_ch // 4)
        for layer in self.temb:
            temb = nonlinearity(layer(temb))

        cond_feats = self.cond_encoder(mask) if mask is not None else [None] * self.num_resolutions

        h = self.conv_in(x)
        skips = []
        for i in range(self.num_resolutions):
            for j, blk in enumerate(self.down[i].block):
                gamma = beta = None
                if cond_feats[i] is not None:
                    gamma, beta = self.film[i](cond_feats[i])
                h = blk(h, temb, cond_gamma=gamma, cond_beta=beta)

            skips.append(h)
            if hasattr(self.down[i], "downsample"):
                h = self.down[i].downsample(h)
            # if save_wt and i == 0:
            #     self._save_wavelet_features(h, t, save_dir, prefix="down2")

        # Mid
        h = self.mid_block1(h, temb)
        h = self.mid_reduce(h)
        h = self.mid_wt(h)
        h = self.mid_expand(h)
        h = self.mid_block2(h, temb)

        # Up
        for i in range(self.num_resolutions):
            up = self.up[i]
            skip = skips.pop()
            s = up.skip_proj(skip)
            h = up.block0(torch.cat([h, s], dim=1), temb)
            h = up.block1(h, temb)
            if hasattr(up, "upsample"):
                h = up.upsample(h)

            # if save_wt and i == self.num_resolutions - 3:
            #     self._save_wavelet_features(h, t, save_dir, prefix="up2")

        h = nonlinearity(self.norm_out(h))
        return self.conv_out(h)

    def _save_wavelet_features(self, h, t, save_dir, prefix="layer"):
        import pywt, os
        import matplotlib.pyplot as plt
        import numpy as np

        os.makedirs(save_dir, exist_ok=True)

        feat = h.detach().cpu().numpy()[0]  # [C,H,W]
        C, H, W = feat.shape
        ch_show = min(8, C)
        t0 = int(t.flatten()[0].item())

        def enhance(x, gamma=0.5, eps=1e-8):
            """增强可视化对比度（适合弱高频特征）"""
            x = x - x.min()
            x = x / (x.max() + eps)
            x = np.power(x, gamma)  # 提亮暗部
            return x

        for ch in range(ch_show):
            f = feat[ch]
            f_norm = enhance(f, gamma=1.0)  # 保留原通道对比度
            plt.imsave(os.path.join(save_dir, f"{prefix}_t{t0}_ch{ch}_beforeWT.png"),
                    f_norm, cmap='gray')

            # ---- 小波分解 ----
            LL1, (LH1, HL1, HH1) = pywt.dwt2(f, 'haar')
            LL2, (LH2, HL2, HH2) = pywt.dwt2(LL1, 'haar')

            subbands = {
                "LL1": LL1, "LH1": LH1, "HL1": HL1, "HH1": HH1,
                "LL2": LL2, "LH2": LH2, "HL2": HL2, "HH2": HH2,
            }

            # ---- 动态增强可视化 ----
            for name, arr in subbands.items():
                # 高频子带自动放大
                if name in ["LH1", "HL1", "HH1", "LH2", "HL2", "HH2"]:
                    # 放大系数根据能量自动调整
                    scale = np.sqrt(np.mean(np.square(subbands["LL1"])) /
                                    (np.mean(np.square(arr)) + 1e-8))
                    scale = np.clip(scale, 2, 10)  # 防止过爆
                    arr_vis = enhance(arr * scale, gamma=0.5)
                else:
                    arr_vis = enhance(arr, gamma=1.0)

                out_path = os.path.join(save_dir, f"{prefix}_t{t0}_ch{ch}_{name}.png")
                plt.imsave(out_path, arr_vis, cmap='gray')
