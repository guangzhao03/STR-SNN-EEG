import torch
import torch.nn as nn
import torch.nn.functional as F
from spikingjelly.clock_driven.neuron import MultiStepLIFNode
from timm.models.layers import trunc_normal_
from timm.models.registry import register_model

from eeg_dataset import patch_intervals
from seed_channel_groups import CHANNEL_TO_HEMISPHERE, CHANNEL_TO_REGION, NUM_REGIONS

__all__ = ['eeg_spikformer_str']

SCORE_FUSION = {
    "str_style": {"alpha": 1.0, "beta": 0.0, "gamma": 0.0, "delta": 0.0},
    "eeg_cb": {"alpha": 0.7, "beta": 0.3, "gamma": 0.0, "delta": 0.0},
    "eeg_cb_temp": {"alpha": 0.6, "beta": 0.25, "gamma": 0.0, "delta": 0.15},
    "eeg_aware_full": {"alpha": 0.55, "beta": 0.25, "gamma": 0.10, "delta": 0.10},
    "none": {"alpha": 1.0, "beta": 0.0, "gamma": 0.0, "delta": 0.0},
}


def minmax_norm(score, eps=1e-6):
    min_val = score.min(dim=-1, keepdim=True)[0]
    max_val = score.max(dim=-1, keepdim=True)[0]
    return (score - min_val) / (max_val - min_val + eps)


class EEGPatchEmbedding(nn.Module):
    def __init__(self, in_channels=310, embed_dim=128, kernel_size=4, stride=2, padding=1):
        super().__init__()
        self.proj = nn.Conv1d(
            in_channels, embed_dim,
            kernel_size=kernel_size, stride=stride, padding=padding, bias=False
        )
        self.bn = nn.BatchNorm1d(embed_dim)
        self.lif = MultiStepLIFNode(tau=2.0, detach_reset=True, backend='torch')

    def forward(self, x):
        T, B, C, L = x.shape
        x = x.flatten(0, 1)
        x = self.proj(x)
        x = self.bn(x)
        _, C_emb, N = x.shape
        x = x.view(T, B, C_emb, N)
        x = self.lif(x)
        x = x.transpose(-1, -2)
        return x


class TemporalChannelAttention(nn.Module):
    def __init__(self, channel, T, kernel_sizes=(1, 3, 5), reduction=4):
        super().__init__()
        self.q_dw_branches = nn.ModuleList([
            nn.Conv1d(channel, channel, kernel_size=k, padding='same', groups=channel, bias=False)
            for k in kernel_sizes
        ])
        self.q_fusion = nn.Sequential(
            nn.Conv1d(channel * len(kernel_sizes), channel, kernel_size=1, bias=False),
            nn.BatchNorm1d(channel)
        )

        mid_channel = max(channel // reduction, 8)
        self.k_bottleneck = nn.Sequential(
            nn.Conv1d(channel, mid_channel, kernel_size=1, bias=False),
            nn.BatchNorm1d(mid_channel),
            MultiStepLIFNode(tau=2.0, detach_reset=True, backend='torch'),
            nn.Conv1d(mid_channel, channel, kernel_size=1, bias=False),
            nn.BatchNorm1d(channel)
        )

        self.attn_lif = MultiStepLIFNode(tau=1.5, v_threshold=0.5, detach_reset=True, backend='torch')

    def forward(self, x):
        T, B, C, N = x.shape
        x_mean = x.mean(dim=3)
        x_in = x_mean.permute(1, 2, 0)

        q_list = [branch(x_in) for branch in self.q_dw_branches]
        Q = self.q_fusion(torch.cat(q_list, dim=1))
        K = self.k_bottleneck(x_in)

        attention_potential = (Q * K).permute(2, 0, 1)
        spike_mask = self.attn_lif(attention_potential)

        x_refined = x * spike_mask.unsqueeze(-1)
        return x_refined, spike_mask


class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        norm_x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return norm_x * self.weight


class SSA(nn.Module):
    def __init__(self, dim, num_heads=4, qkv_bias=False, qk_scale=None, attn_drop=0., proj_drop=0., sr_ratio=1):
        super().__init__()
        assert dim % num_heads == 0
        self.dim = dim
        self.num_heads = num_heads
        self.scale = 0.125

        self.q_linear = nn.Linear(dim, dim)
        self.q_bn = nn.BatchNorm1d(dim)
        self.q_lif = MultiStepLIFNode(tau=2.0, detach_reset=True, backend='torch')

        self.k_linear = nn.Linear(dim, dim)
        self.k_bn = nn.BatchNorm1d(dim)
        self.k_lif = MultiStepLIFNode(tau=2.0, detach_reset=True, backend='torch')

        self.v_linear = nn.Linear(dim, dim)
        self.v_bn = nn.BatchNorm1d(dim)
        self.v_lif = MultiStepLIFNode(tau=2.0, detach_reset=True, backend='torch')

        self.attn_lif = MultiStepLIFNode(tau=2.0, v_threshold=0.5, detach_reset=True, backend='torch')

        self.proj_linear = nn.Linear(dim, dim)
        self.proj_bn = nn.BatchNorm1d(dim)
        self.proj_lif = MultiStepLIFNode(tau=2.0, detach_reset=True, backend='torch')

    def forward(self, x):
        T, B, N, C = x.shape
        x_for_qkv = x.flatten(0, 1)

        q_linear_out = self.q_linear(x_for_qkv)
        q_linear_out = self.q_bn(q_linear_out.transpose(-1, -2)).transpose(-1, -2).reshape(T, B, N, C).contiguous()
        q_linear_out = self.q_lif(q_linear_out)
        q = q_linear_out.reshape(T, B, N, self.num_heads, C // self.num_heads).permute(0, 1, 3, 2, 4).contiguous()

        k_linear_out = self.k_linear(x_for_qkv)
        k_linear_out = self.k_bn(k_linear_out.transpose(-1, -2)).transpose(-1, -2).reshape(T, B, N, C).contiguous()
        k_linear_out = self.k_lif(k_linear_out)
        k = k_linear_out.reshape(T, B, N, self.num_heads, C // self.num_heads).permute(0, 1, 3, 2, 4).contiguous()

        v_linear_out = self.v_linear(x_for_qkv)
        v_linear_out = self.v_bn(v_linear_out.transpose(-1, -2)).transpose(-1, -2).reshape(T, B, N, C).contiguous()
        v_linear_out = self.v_lif(v_linear_out)
        v = v_linear_out.reshape(T, B, N, self.num_heads, C // self.num_heads).permute(0, 1, 3, 2, 4).contiguous()

        attn = (q @ k.transpose(-2, -1)) * self.scale
        x = attn @ v
        x = x.transpose(2, 3).reshape(T, B, N, C).contiguous()
        x = self.attn_lif(x)

        x = x.flatten(0, 1)
        x = self.proj_lif(
            self.proj_bn(self.proj_linear(x).transpose(-1, -2)).transpose(-1, -2).reshape(T, B, N, C)
        )
        return x


class MLP(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None, drop=0.):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features

        self.fc1_linear = nn.Linear(in_features, hidden_features)
        self.fc1_bn = nn.BatchNorm1d(hidden_features)
        self.fc1_lif = MultiStepLIFNode(tau=2.0, detach_reset=True, backend='torch')

        self.fc2_linear = nn.Linear(hidden_features, out_features)
        self.fc2_bn = nn.BatchNorm1d(out_features)
        self.fc2_lif = MultiStepLIFNode(tau=2.0, detach_reset=True, backend='torch')

        self.c_hidden = hidden_features
        self.c_output = out_features

    def forward(self, x):
        T, B, N, C = x.shape
        x_ = x.flatten(0, 1)

        x = self.fc1_linear(x_)
        x = self.fc1_bn(x.transpose(-1, -2)).transpose(-1, -2).reshape(T, B, N, self.c_hidden).contiguous()
        x = self.fc1_lif(x)

        x = self.fc2_linear(x.flatten(0, 1))
        x = self.fc2_bn(x.transpose(-1, -2)).transpose(-1, -2).reshape(T, B, N, C).contiguous()
        x = self.fc2_lif(x)
        return x


class TokenScoreModule(nn.Module):
    def __init__(self, score_mode="str_style", num_tokens=7, window_size=16, use_hemisphere=True):
        super().__init__()
        self.score_mode = score_mode
        self.num_tokens = num_tokens
        self.intervals = patch_intervals(window_size)
        self.use_hemisphere = use_hemisphere

        self.register_buffer("channel_to_region", torch.tensor(CHANNEL_TO_REGION, dtype=torch.long))
        self.register_buffer("channel_to_hemi", torch.tensor(CHANNEL_TO_HEMISPHERE, dtype=torch.float32))

        if score_mode in ("eeg_cb", "eeg_cb_temp", "eeg_aware_full"):
            self.G = nn.Parameter(torch.ones(62, 5))
        if score_mode == "eeg_aware_full":
            self.A_region = nn.Parameter(torch.ones(NUM_REGIONS))
            if use_hemisphere:
                self.A_hemi = nn.Parameter(torch.ones(2))

    def l1_gate_penalty(self):
        if hasattr(self, "G"):
            return 1e-5 * self.G.abs().mean()
        return 0.0

    def _patch_energy(self, raw_x):
        """raw_x: [B, 310, L] -> [B, 62, 5, N] mean abs energy per patch."""
        B, _, L = raw_x.shape
        feat = raw_x.view(B, 62, 5, L)
        chunks = [feat[:, :, :, s:e].abs().mean(dim=-1) for s, e in self.intervals]
        return torch.stack(chunks, dim=-1)

    def _patch_scores_from_raw(self, raw_x, weight_mode="cb"):
        """raw_x: [B, 310, L] -> [B, N] token scores (vectorized)."""
        patch_energy = self._patch_energy(raw_x)  # [B, 62, 5, N]

        if weight_mode == "cb":
            g = F.softplus(self.G).view(1, 62, 5, 1)
            return (patch_energy * g).mean(dim=(1, 2))

        if weight_mode == "region":
            pv = patch_energy.mean(dim=2)  # [B, 62, N]
            region_w = F.softplus(self.A_region)
            rw = region_w[self.channel_to_region].view(1, 62, 1)
            s = (pv * rw).sum(dim=1)
            if hasattr(self, "A_hemi"):
                hemi_w = F.softplus(self.A_hemi)
                hw = (
                    self.channel_to_hemi[:, 0] * hemi_w[0]
                    + self.channel_to_hemi[:, 1] * hemi_w[1]
                ).view(1, 62, 1)
                s = s + 0.5 * (pv * hw).sum(dim=1)
            return s / 62.0

        return patch_energy.mean(dim=(1, 2))

    def forward(self, x_guide_flat, raw_x, temp_stability=None):
        raw_activity = x_guide_flat.abs().mean(dim=[0, 3])
        spatial_mean = x_guide_flat.mean(dim=2, keepdim=True)
        raw_saliency = (x_guide_flat - spatial_mean).abs().mean(dim=[0, 3])
        s_str = minmax_norm(raw_activity) + minmax_norm(raw_saliency)

        weights = SCORE_FUSION.get(self.score_mode, SCORE_FUSION["str_style"])
        if self.score_mode in ("none", "str_style"):
            return s_str

        parts = [weights["alpha"] * minmax_norm(s_str)]
        if weights["beta"] > 0:
            s_cb = self._patch_scores_from_raw(raw_x, weight_mode="cb")
            parts.append(weights["beta"] * minmax_norm(s_cb))
        if weights["delta"] > 0 and temp_stability is not None:
            parts.append(weights["delta"] * minmax_norm(temp_stability))
        if weights["gamma"] > 0 and self.score_mode == "eeg_aware_full":
            s_topo = self._patch_scores_from_raw(raw_x, weight_mode="region")
            parts.append(weights["gamma"] * minmax_norm(s_topo))

        return sum(parts)


class SparseBlock(nn.Module):
    def __init__(self, dim, num_heads, mlp_ratio=4., qkv_bias=False, qk_scale=None, drop=0., attn_drop=0.,
                 drop_path=0., norm_layer=nn.LayerNorm, sr_ratio=1, T=2, keep_rate=1.0,
                 score_mode="str_style", window_size=16):
        super().__init__()
        self.dim = dim
        self.keep_rate = keep_rate
        self.score_mode = score_mode

        self.norm1 = RMSNorm(dim)
        self.attention_guide = TemporalChannelAttention(dim, T)
        self.attn = SSA(dim, num_heads=num_heads, qkv_bias=qkv_bias, qk_scale=qk_scale,
                        attn_drop=attn_drop, proj_drop=drop, sr_ratio=sr_ratio)

        self.norm2 = RMSNorm(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = MLP(in_features=dim, hidden_features=mlp_hidden_dim)

        n_tokens = (window_size + 2 * 1 - 4) // 2 + 1
        self.token_scorer = TokenScoreModule(score_mode=score_mode, num_tokens=n_tokens, window_size=window_size)

    def forward(self, x, raw_x=None, temp_stability=None):
        T, B, N, C = x.shape

        x_for_guide = x.permute(0, 1, 3, 2)
        x_refined, _ = self.attention_guide(x_for_guide)
        x_refined = x_refined.permute(0, 1, 3, 2)

        x_guide_flat = x + x_refined
        x_flat = x

        if raw_x is None:
            raw_x = torch.zeros(B, 310, 1, device=x.device, dtype=x.dtype)

        guided_score = self.token_scorer(x_guide_flat, raw_x, temp_stability)

        k = max(1, min(N, int(round(N * float(self.keep_rate)))))

        if k == N or self.score_mode == "none":
            x_kept = x_guide_flat
            kept_ratio = 1.0
            x_kept = x_kept + self.attn(self.norm1(x_kept))
            x_kept = x_kept + self.mlp(self.norm2(x_kept))
            return x_kept, kept_ratio

        topk_indices = torch.topk(guided_score, k, dim=-1).indices
        gather_indices = topk_indices.unsqueeze(0).unsqueeze(-1).expand(T, -1, -1, C)
        x_kept = torch.gather(x_guide_flat, 2, gather_indices)
        kept_ratio = k / float(N)

        x_kept = x_kept + self.attn(self.norm1(x_kept))
        x_kept = x_kept + self.mlp(self.norm2(x_kept))

        x_out_flat = x_flat.clone()
        x_out_flat.scatter_(2, gather_indices, x_kept)

        return x_out_flat, kept_ratio


class EEGSpikformer(nn.Module):
    def __init__(self,
                 in_channels=310,
                 window_size=16,
                 num_classes=3,
                 embed_dim=128,
                 depth=2,
                 num_heads=4,
                 mlp_ratio=4,
                 T=2,
                 keep_rate=1.0,
                 score_mode="str_style"):
        super().__init__()
        self.num_classes = num_classes
        self.embed_dim = embed_dim
        self.T = T
        self.score_mode = score_mode
        self.window_size = window_size
        if score_mode == "none":
            keep_rate = 1.0
        self.keep_rate = keep_rate

        self.patch_embed = EEGPatchEmbedding(
            in_channels=in_channels,
            embed_dim=embed_dim,
            kernel_size=4, stride=2, padding=1
        )

        self.N = (window_size + 2 * 1 - 4) // 2 + 1
        self.pos_embed = nn.Parameter(torch.zeros(1, 1, self.N, self.embed_dim))
        self.pos_drop = nn.Dropout(p=0.0)

        self.block = nn.ModuleList([
            SparseBlock(
                dim=embed_dim,
                num_heads=num_heads,
                mlp_ratio=mlp_ratio,
                keep_rate=keep_rate,
                T=T,
                drop=0.1,
                attn_drop=0.1,
                score_mode=score_mode,
                window_size=window_size,
            )
            for _ in range(depth)
        ])

        self.norm = nn.LayerNorm(embed_dim)
        self.head = nn.Linear(embed_dim, num_classes)

        self.apply(self._init_weights)

    def gate_l1_penalty(self):
        total = torch.tensor(0.0, device=next(self.parameters()).device)
        for blk in self.block:
            total = total + blk.token_scorer.l1_gate_penalty()
        return total

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def forward_features(self, x, temp_stability=None):
        raw_x = x
        if x.dim() == 3:
            x = x.unsqueeze(0).repeat(self.T, 1, 1, 1)

        x = self.patch_embed(x)
        x = x + self.pos_embed
        x = self.pos_drop(x)

        kept_ratios = []
        for blk in self.block:
            x, kr = blk(x, raw_x=raw_x, temp_stability=temp_stability)
            kept_ratios.append(kr)

        self.last_kept_ratio = float(sum(kept_ratios) / len(kept_ratios))

        x = x.mean(dim=2)
        x = self.norm(x)
        return x

    def forward(self, x, temp_stability=None):
        x = self.forward_features(x, temp_stability=temp_stability)
        x = self.head(x)
        x = x.mean(dim=0)
        return x


@register_model
def eeg_spikformer_str(
    pretrained=False,
    in_channels=310,
    window_size=16,
    keep_rate=1.0,
    num_classes=3,
    score_mode="str_style",
    **kwargs
):
    if score_mode == "none":
        keep_rate = 1.0
    model = EEGSpikformer(
        in_channels=in_channels,
        window_size=window_size,
        num_classes=num_classes,
        embed_dim=64,
        depth=1,
        num_heads=2,
        keep_rate=keep_rate,
        score_mode=score_mode,
        **kwargs
    )
    return model
