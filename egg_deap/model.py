import torch
import torch.nn as nn
from spikingjelly.clock_driven.neuron import MultiStepLIFNode
from timm.models.layers import trunc_normal_
from timm.models.registry import register_model

__all__ = ['eeg_spikformer_str']

# ==========================================
# 1. 脑电时序特征提取 (替换原有的 2D SPS)
# ==========================================
class EEGPatchEmbedding(nn.Module):
    def __init__(self, in_channels=32, embed_dim=256, kernel_size=8, stride=4, padding=2):
        """
        利用 1D 卷积对脑电滑动窗口数据进行时序 Patch 划分
        """
        super().__init__()
        self.proj = nn.Conv1d(
            in_channels, embed_dim,
            kernel_size=kernel_size, stride=stride, padding=padding, bias=False
        )
        self.bn = nn.BatchNorm1d(embed_dim)
        self.lif = MultiStepLIFNode(tau=2.0, detach_reset=True, backend='cupy')

    def forward(self, x):
        # 输入维度预期: [T, B, C, L]
        # T: 时间步, B: 批次大小, C: 通道数(32), L: 窗口长度(128)
        T, B, C, L = x.shape

        # 融合 T 和 B 以便通过 1D 卷积和 BatchNorm
        x = x.flatten(0, 1)     # [T*B, C, L]
        x = self.proj(x)        # [T*B, embed_dim, N]
        x = self.bn(x)

        # 恢复 T 和 B 维度
        _, C_emb, N = x.shape
        x = x.view(T, B, C_emb, N)

        # SNN 脉冲激活
        x = self.lif(x)

        # 转换为 Transformer 兼容维度: [T, B, N, embed_dim]
        x = x.transpose(-1, -2)
        return x

# ==========================================
# 2. 你原有的核心模块 (这里以你提供的注意力机制为例)
# ==========================================
class TemporalChannelAttention(nn.Module):
    def __init__(self, channel, T, kernel_sizes=[1, 3, 5], reduction=4):
        super().__init__()
        self.T = T
        self.channel = channel

        # --- Time Branch (Linear) ---
        self.q_dw_branches = nn.ModuleList([
            nn.Conv1d(channel, channel, kernel_size=k, padding='same', groups=channel, bias=False)
            for k in kernel_sizes
        ])
        self.q_fusion = nn.Sequential(
            nn.Conv1d(channel * len(kernel_sizes), channel, kernel_size=1, bias=False),
            nn.BatchNorm1d(channel)
        )

        # --- Channel Branch (Bottleneck) ---
        mid_channel = max(channel // reduction, 8)
        self.k_bottleneck = nn.Sequential(
            nn.Conv1d(channel, mid_channel, kernel_size=1, bias=False),
            nn.BatchNorm1d(mid_channel),
            MultiStepLIFNode(tau=2.0, detach_reset=True, backend='torch'),
            nn.Conv1d(mid_channel, channel, kernel_size=1, bias=False),
            nn.BatchNorm1d(channel)
        )

        # --- Spike Generator ---
        self.attn_lif = MultiStepLIFNode(tau=1.5, v_threshold=0.5, detach_reset=True, backend='torch')

    def forward(self, x):
        # 脑电数据输入格式: [T, B, C, N] (N 为滑动窗口提取出的 Patch 序列长度)
        T, B, C, N = x.shape

        # 1. Feature Squeeze: 沿着序列维度 N 求均值，提取全局通道特征
        x_mean = x.mean(dim=3)               # [T, B, C]
        x_in = x_mean.permute(1, 2, 0)       # [B, C, T]

        # 2. Time & Channel processing
        q_list = [branch(x_in) for branch in self.q_dw_branches]
        Q = self.q_fusion(torch.cat(q_list, dim=1)) # [B, C, T]
        K = self.k_bottleneck(x_in)                 # [B, C, T]

        # 3. Interaction (Additive)
        attention_potential = (Q * K).permute(2, 0, 1) # [T, B, C]

        # 4. Generate Binary Mask
        spike_mask = self.attn_lif(attention_potential) # [T, B, C]

        # 5. Apply Mask (广播到序列维度 N)
        # 注意这里从 unsqueeze(-1).unsqueeze(-1) 改为了单个 unsqueeze(-1)
        x_refined = x * spike_mask.unsqueeze(-1)

        return x_refined, spike_mask

class RMSNorm(nn.Module):

    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        # Handle sparse input [T, B, k, C]
        if x.shape[-1] == self.weight.shape[0]:
            return self._norm(x)

        # Handle standard [T, B, C, H, W]
        if x.dim() == 5:
            x_perm = x.permute(0, 1, 3, 4, 2)
            out = self._norm(x_perm)
            return out.permute(0, 1, 4, 2, 3)

        # Handle [B, C, T]
        elif x.dim() == 3:
            x_perm = x.permute(0, 2, 1)
            out = self._norm(x_perm)
            return out.permute(0, 2, 1)

        # Handle [B, C, H, W]
        elif x.dim() == 4:
            x_perm = x.permute(0, 2, 3, 1)
            out = self._norm(x_perm)
            return out.permute(0, 3, 1, 2)

        else:
            return self._norm(x)

    def _norm(self, x):
        norm_x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return norm_x * self.weight

class SSA(nn.Module):
    """
    Spiking Self-Attention Module.
    """
    def __init__(self, dim, num_heads=8, qkv_bias=False, qk_scale=None, attn_drop=0., proj_drop=0., sr_ratio=1):
        super().__init__()
        assert dim % num_heads == 0, f"dim {dim} should be divided by num_heads {num_heads}."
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

        x_for_qkv = x.flatten(0, 1)  # TB, N, C

        # Query
        q_linear_out = self.q_linear(x_for_qkv)
        q_linear_out = self.q_bn(q_linear_out.transpose(-1, -2)).transpose(-1, -2).reshape(T, B, N, C).contiguous()
        q_linear_out = self.q_lif(q_linear_out)
        q = q_linear_out.reshape(T, B, N, self.num_heads, C//self.num_heads).permute(0, 1, 3, 2, 4).contiguous()

        # Key
        k_linear_out = self.k_linear(x_for_qkv)
        k_linear_out = self.k_bn(k_linear_out.transpose(-1, -2)).transpose(-1, -2).reshape(T, B, N, C).contiguous()
        k_linear_out = self.k_lif(k_linear_out)
        k = k_linear_out.reshape(T, B, N, self.num_heads, C//self.num_heads).permute(0, 1, 3, 2, 4).contiguous()

        # Value
        v_linear_out = self.v_linear(x_for_qkv)
        v_linear_out = self.v_bn(v_linear_out.transpose(-1, -2)).transpose(-1, -2).reshape(T, B, N, C).contiguous()
        v_linear_out = self.v_lif(v_linear_out)
        v = v_linear_out.reshape(T, B, N, self.num_heads, C//self.num_heads).permute(0, 1, 3, 2, 4).contiguous()

        # Attention
        attn = (q @ k.transpose(-2, -1)) * self.scale
        x = attn @ v
        x = x.transpose(2, 3).reshape(T, B, N, C).contiguous()
        x = self.attn_lif(x)

        # Projection
        x = x.flatten(0, 1)
        x = self.proj_lif(self.proj_bn(self.proj_linear(x).transpose(-1, -2)).transpose(-1, -2).reshape(T, B, N, C))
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
        # x is [T, B, N, C]
        T, B, N, C = x.shape
        x_ = x.flatten(0, 1)
        x = self.fc1_linear(x_)
        x = self.fc1_bn(x.transpose(-1, -2)).transpose(-1, -2).reshape(T, B, N, self.c_hidden).contiguous()
        x = self.fc1_lif(x)

        x = self.fc2_linear(x.flatten(0, 1))
        x = self.fc2_bn(x.transpose(-1, -2)).transpose(-1, -2).reshape(T, B, N, C).contiguous()
        x = self.fc2_lif(x)
        return x


# ----------------------------------------------------------------------
# 【注意】请将下面这个 DummyBlock 替换为你写好的、包含 STR-Pruner 的真实 Block！
# 只要你的 Block 接收 [T, B, N, C] 的输入，并输出同样形状的张量即可。
# ----------------------------------------------------------------------
class SparseBlock(nn.Module):
    """
    Spikformer Block with Dynamic Pruning (Adapted for 1D EEG Sequences)
    """
    def __init__(self, dim, num_heads, mlp_ratio=4., qkv_bias=False, qk_scale=None, drop=0., attn_drop=0.,
                 drop_path=0., norm_layer=nn.LayerNorm, sr_ratio=1, T=4, kernel_size_t=2, kernel_size_c=1, keep_rate=0.3, alpha=0.5):
        super().__init__()

        # 1. Base parameters
        self.dim = dim
        self.keep_rate = keep_rate

        # 2. Pre-processing and Enhancement
        # 注意：确认你本地有 RMSNorm 的定义，如果没有，可以临时换回 nn.LayerNorm(dim)
        self.norm1 = RMSNorm(dim)

        # Temporal-Channel Attention for guide generation
        self.attention_guide = TemporalChannelAttention(dim, T)

        # 3. Sparse Operators (SSA & MLP)
        self.attn = SSA(dim, num_heads=num_heads, qkv_bias=qkv_bias, qk_scale=qk_scale,
                        attn_drop=attn_drop, proj_drop=drop, sr_ratio=sr_ratio)

        self.norm2 = RMSNorm(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = MLP(in_features=dim, hidden_features=mlp_hidden_dim)

    def forward(self, x):
        # 【修改点 1】：脑电架构中，传入的直接是 [T, B, N, C]
        T, B, N, C = x.shape

        # --- Step 1: Prepare Feature for Scoring ---
        # 你的 TemporalChannelAttention 内部使用了 Conv1d，它期望通道在倒数第二维，所以进行转置
        # [T, B, N, C] -> [T, B, C, N]
        x_for_guide = x.permute(0, 1, 3, 2)
        x_refined, _ = self.attention_guide(x_for_guide)

        # 将引导特征转回 [T, B, N, C] 以便残差相加
        x_refined = x_refined.permute(0, 1, 3, 2)

        # Fusion for Scoring (此时 x_guide_flat 和 x_flat 已经是在 N 这个维度上了)
        x_guide_flat = x + x_refined
        x_flat = x

        # --- Step 2: Scoring ---
        # 1. Temporal Variance (Activity)
        raw_activity = x_guide_flat.abs().mean(dim=[0, 3])

        # 2. Spatial Saliency (这里的 Spatial 对于 EEG 来说就是 Sequence Length 维度上的显著性)
        spatial_mean = x_guide_flat.mean(dim=2, keepdim=True)
        raw_saliency = (x_guide_flat - spatial_mean).abs().mean(dim=[0, 3])

        def normalize(score):
            min_val = score.min(dim=-1, keepdim=True)[0]
            max_val = score.max(dim=-1, keepdim=True)[0]
            return (score - min_val) / (max_val - min_val + 1e-6)

        norm_activity = normalize(raw_activity)
        norm_saliency = normalize(raw_saliency)

        # Combined Score
        guided_score = norm_activity + norm_saliency

        # --- Step 3: Top-K Selection ---
        k = max(1, min(N, int(round(N * float(self.keep_rate)))))

        # ✅ keep_rate=1.0 直接 dense（不做 gather/scatter）
        if k == N:
            x_kept = x_guide_flat
            kept_ratio = 1.0

            # --- Step 5: Sparse Computation (dense) ---
            x_kept = x_kept + self.attn(self.norm1(x_kept))
            x_kept = x_kept + self.mlp(self.norm2(x_kept))

            x_out_flat = x_kept
            return x_out_flat, kept_ratio

        # ✅ keep_rate<1.0 才做 topk gather/scatter
        topk_indices = torch.topk(guided_score, k, dim=-1).indices  # [B, k]
        gather_indices = topk_indices.unsqueeze(0).unsqueeze(-1).expand(T, -1, -1, C)  # [T,B,k,C]
        x_kept = torch.gather(x_guide_flat, 2, gather_indices)  # [T,B,k,C]
        kept_ratio = k / float(N)

        # --- Step 5: Sparse Computation ---
        x_kept = x_kept + self.attn(self.norm1(x_kept))
        x_kept = x_kept + self.mlp(self.norm2(x_kept))

        # --- Step 6: Restore & Residual Connection ---
        x_out_flat = x_flat.clone()
        x_out_flat.scatter_(2, gather_indices, x_kept)

        return x_out_flat, kept_ratio
# ==========================================
# 3. 针对 DEAP 重构的 Spikformer 主干网络
# ==========================================
class EEGSpikformer(nn.Module):
    def __init__(self,
                 in_channels=32,
                 window_size=128,
                 num_classes=2,  # 二分类：Arousal 或 Valence
                 embed_dim=256,
                 depth=4,
                 num_heads=8,
                 mlp_ratio=4,
                 T=4,
                 keep_rate=1.0):
        super().__init__()
        self.num_classes = num_classes
        self.embed_dim = embed_dim
        self.T = T

        # 初始化 EEG Patch Embedding
        self.patch_embed = EEGPatchEmbedding(
            in_channels=in_channels,
            embed_dim=embed_dim,
            kernel_size=8, stride=4, padding=2
        )

        # 动态计算经过 1D 卷积后的 Patch 数量 (序列长度 N)
        self.N = (window_size + 2 * 2 - 8) // 4 + 1

        # 初始化 1D 序列绝对位置编码
        self.pos_embed = nn.Parameter(torch.zeros(1, 1, self.N, self.embed_dim))
        self.pos_drop = nn.Dropout(p=0.0)

        # 构建引入了 STR-Pruner 的 Spiking Transformer Blocks (直接作为属性，不使用 setattr)
        self.block = nn.ModuleList([
        SparseBlock(
        dim=embed_dim,
        num_heads=num_heads,
        mlp_ratio=mlp_ratio,
        keep_rate=keep_rate, # 这里就可以动态控制你论文里的核心参数：剪枝率了！
    )
    for _ in range(depth)
])

        # 全局池化与分类头
        self.norm = nn.LayerNorm(embed_dim)
        self.head = nn.Linear(embed_dim, num_classes) if num_classes > 0 else nn.Identity()

        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)
        elif isinstance(m, nn.Parameter):
            trunc_normal_(m, std=.02)

    def forward_features(self, x):
        # 1. 脑电数据处理机制转换 (补充时间步 T)
        # 从 DataLoader 出来的脑电张量通常是 [B, C, L]
        if x.dim() == 3:
            # 复制 T 步，模拟静态输入序列 [T, B, C, L]
            x = x.unsqueeze(0).repeat(self.T, 1, 1, 1)

        # 2. Patch Embedding: 输出格式自动变为 [T, B, N, embed_dim]
        x = self.patch_embed(x)

        # 3. 注入位置编码
        x = x + self.pos_embed
        x = self.pos_drop(x)

        # 4. 逐层通过含有 STR-Pruner 的 Spiking Transformer Blocks
        kept_ratios = []
        for blk in self.block:
            x, kr = blk(x)
            kept_ratios.append(kr)

        # 记录平均保留率（论文里用）
        self.last_kept_ratio = float(sum(kept_ratios) / len(kept_ratios))

        # 5. 特征聚合 (沿序列维度 N 进行全局平均池化)
        # x 形状变化: [T, B, N, embed_dim] -> [T, B, embed_dim]
        x = x.mean(dim=2)
        x = self.norm(x)
        return x

    def forward(self, x):
        # 提取时序特征
        x = self.forward_features(x) # [T, B, embed_dim]

        # 线性分类头映射
        x = self.head(x)             # [T, B, num_classes]

        # 对 T 个时间步的输出结果求均值，作为最终预测 (符合 SNN 放电率解码逻辑)
        x = x.mean(dim=0)            # [B, num_classes]
        return x

# @register_model
# def eeg_spikformer_str(pretrained=False, in_channels=32, window_size=128, **kwargs):
#     model = EEGSpikformer(
#         in_channels=in_channels, window_size=window_size, num_classes=2,
#         embed_dim=128, depth=2, num_heads=4, T=2, keep_rate=keep_rate,**kwargs
#     )
#     return model
@register_model
def eeg_spikformer_str(pretrained=False, in_channels=32, window_size=128, keep_rate=1.0, **kwargs):
    model = EEGSpikformer(
        in_channels=in_channels,
        window_size=window_size,
        num_classes=2,
        embed_dim=128, depth=2, num_heads=4,
        keep_rate=keep_rate,   # ✅ 现在来自参数
        **kwargs
    )
    return model
