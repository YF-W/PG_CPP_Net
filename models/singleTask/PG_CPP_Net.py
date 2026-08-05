"""
Integrated BASE module:
- Stage1: stable feature extraction (from original pkl), zscore, KMeans -> save stable_features_*.pkl, personality_labels_*.pkl, zscore_params, kmeans model
- Stage2: read stage1 outputs, train AutoEncoder + classifier, generate p_vector and three modality vectors (broadcastable), save model and outputs
"""
# BASE.py
import os
import pickle
from collections import defaultdict
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


import torch
from torch import nn, einsum
import torch.nn.functional as F
from einops import rearrange, repeat
from typing import Optional, Tuple, Dict




# =================== 个性聚类 =================== #
class PersonalityClustering(nn.Module):
    def __init__(self, feature_dim, max_prototypes=8, tau=0.2, momentum=0.999):
        super().__init__()
        self.max_prototypes = max_prototypes
        self.tau = tau
        self.momentum = momentum

        self.register_buffer("prototypes", torch.zeros(max_prototypes, feature_dim))
        self.register_buffer("num_active", torch.tensor(2))

        # init
        self.prototypes[0] = F.normalize(torch.randn(feature_dim), dim=-1)
        self.prototypes[1] = F.normalize(torch.randn(feature_dim), dim=-1)

        self.step = 0

    def forward(self, x):
        x = F.normalize(x, dim=-1)
        K = max(1, self.num_active.item())
        proto = self.prototypes[:K].detach()

        sim = torch.matmul(x, proto.t()) / self.tau
        p = F.softmax(sim, dim=-1)

        return p, proto

    @torch.no_grad()
    def update(self, x):
        self.step += 1

        if self.step % 100 != 0:
            return

        x = F.normalize(x.detach(), dim=-1)
        K = self.num_active.item()

        for xi in x:
            xi = xi.to(self.prototypes.device)
            active = self.prototypes[:K]

            sim = torch.matmul(active, xi)
            prob = F.softmax(sim / self.tau, dim=0)

            max_val, max_idx = prob.max(dim=0)

            # EMA慢更新
            if max_val > 0.8:
                self.prototypes[max_idx] = F.normalize(
                    self.momentum * self.prototypes[max_idx]
                    + (1 - self.momentum) * xi,
                    dim=-1
                )

            elif (torch.max(sim) < 0.2) and (K < self.max_prototypes):
                self.prototypes[K] = xi
                K += 1

        self.num_active = torch.tensor(K, device=self.num_active.device)

# =================== 个性注意力 =================== #
class PersonalityAttention(nn.Module):
    """
    人格条件注意力
    - 每个样本根据人格概率加权原型向量
    """
    def __init__(self, input_dim):
        super().__init__()
        self.out = nn.Linear(input_dim, input_dim)
        self.norm = nn.LayerNorm(input_dim)

        # 初始化为0
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, x, p, proto):
        p_vec = torch.matmul(p, proto)
        p_vec = self.norm(p_vec).unsqueeze(1)
        return x + self.out(p_vec)
    
# =================== 个性Gate =================== #
class PersonalityGate(nn.Module):
    """
    每个原型独立 gate，通过概率加权生成样本调制向量
    """
    def __init__(self, dim):
        super().__init__()
        self.gate_proj = nn.Linear(dim, dim)
        self.norm = nn.LayerNorm(dim)

        nn.init.zeros_(self.gate_proj.weight)
        nn.init.zeros_(self.gate_proj.bias)

    def forward(self, x, p, proto):
        p_vec = torch.matmul(p, proto)
        p_vec = self.norm(p_vec)

        g = torch.sigmoid(self.gate_proj(p_vec))

        return x + 0.01 * g.unsqueeze(1)


class PersonalityModule(nn.Module):
    def __init__(self, input_dim, max_prototypes=8):
        super().__init__()

        self.clustering = PersonalityClustering(input_dim, max_prototypes)

        self.attention = PersonalityAttention(input_dim)
        self.gate = PersonalityGate(input_dim)

        self.fuse = nn.Linear(input_dim, input_dim)

        nn.init.zeros_(self.fuse.weight)
        nn.init.zeros_(self.fuse.bias)

        self._cls_buffer = []

    def forward(self, x_t, x_a, x_v):

        cls = (x_t.mean(1) + x_a.mean(1) + x_v.mean(1)) / 3
        cls = F.normalize(cls, dim=-1)

        self._cls_buffer.append(cls.detach())

        if self.training:
            self.clustering.update(cls)

        p, proto = self.clustering(cls)

        # personality vector
        p_vec = torch.matmul(p, proto).unsqueeze(1)

        # attention / gate
        x_att = self.attention(x_t, p, proto)
        x_gate = self.gate(x_t, p, proto)

        # residual normalization
        delta = (x_att - x_t) + (x_gate - x_t) + p_vec

        #     # ===== 调试 =====
        # print("p shape =", p.shape)
        # print("num_active =", self.clustering.num_active.item())
        # print("p first sample =", p[0])
        # if not hasattr(self, "_debug_printed"):
        #     print("\n========== Personality Debug ==========")
        #     print("cls mean =", cls.mean().item())
        #     print("cls std  =", cls.std().item())
        #     print("p mean   =", p.mean().item())
        #     print("p std    =", p.std().item())
        #     print("proto mean =", proto.mean().item())
        #     print("proto std  =", proto.std().item())
        #     print("K       =", self.clustering.num_active.item())
        #     print("=======================================\n")
        #     self._debug_printed = True
        #     # =================
        
        
        # soft-gate
        gate = torch.sigmoid(self.fuse(delta.mean(1, keepdim=True)))

        x_out = x_t + gate * delta * 0.05

        return x_out, p, proto



        
        



        



        






















class CrossAttention(nn.Module):
    def __init__(
        self,
        dim,
        heads=8,
        dim_head=64,
        dropout=0.1
    ):
        super().__init__()

        inner_dim = dim_head * heads

        self.heads = heads
        self.scale = dim_head ** -0.5

        self.to_q = nn.Linear(dim, inner_dim, bias=False)
        self.to_k = nn.Linear(dim, inner_dim, bias=False)
        self.to_v = nn.Linear(dim, inner_dim, bias=False)

        self.to_out = nn.Sequential(
            nn.Linear(inner_dim, dim),
            nn.Dropout(dropout)
        )


    def forward(self, x, ref):

        # x      : [B,L,D]
        # ref    : [B,L,D]

        q = self.to_q(x)
        k = self.to_k(ref)
        v = self.to_v(ref)

        q = rearrange(
            q,
            'b n (h d)->b h n d',
            h=self.heads
        )
        k = rearrange(
            k,
            'b n (h d)->b h n d',
            h=self.heads
        )
        v = rearrange(
            v,
            'b n (h d)->b h n d',
            h=self.heads
        )
        attn = torch.matmul(
            q,
            k.transpose(-1,-2)
        ) * self.scale
        attn = F.softmax(
            attn,
            dim=-1
        )
        out = torch.matmul(
            attn,
            v
        )
        out = rearrange(
            out,
            'b h n d->b n (h d)'
        )
        return self.to_out(out)

class Attention(nn.Module):
    def __init__(self, dim: int, heads: int = 8, dim_head: int = 64, dropout: float = 0.):
        super().__init__()
        inner_dim = dim_head * heads
        self.heads = heads
        self.scale = dim_head ** -0.5

        self.to_qkv = nn.Linear(dim, inner_dim * 3, bias=False)
        self.to_out = nn.Sequential(
            nn.Linear(inner_dim, dim),
            nn.Dropout(dropout)
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, n, c = x.shape
        qkv = self.to_qkv(x).chunk(3, dim=-1)
        q, k, v = map(lambda t: rearrange(t, 'b n (h d) -> b h n d', h=self.heads), qkv)

        dots = torch.matmul(q, k.transpose(-1, -2)) * self.scale
        attn = F.softmax(dots, dim=-1)
        attn = self.dropout(attn)

        out = torch.matmul(attn, v)
        out = rearrange(out, 'b h n d -> b n (h d)')
        return self.to_out(out)

# 2. 前馈网络模块
class FeedForward(nn.Module):
    def __init__(self, dim: int, mlp_dim: int, dropout: float = 0.):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, mlp_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_dim, dim),
            nn.Dropout(dropout)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

class ModalDiffExtractor(nn.Module):

    def __init__(
        self,
        dim,
        dropout=0.1
    ):
        super().__init__()

        self.cross_gate = nn.Sequential(
            nn.Linear(dim*2, dim),
            nn.LayerNorm(dim),
            nn.GELU(),
            nn.Linear(dim, dim),
            nn.Sigmoid()
        )


        self.self_attn = Attention(
            dim,
            heads=8,
            dropout=dropout
        )

        self.ffn = FeedForward(
            dim,
            dim*4,
            dropout
        )

        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)



    def forward(
        self,
        x,
        ref
    ):

        # x: 当前模态
        # ref: 其他模态融合参考

        gate = self.cross_gate(
            torch.cat(
                [
                    x,
                    ref
                ],
                dim=-1
            )
        )

        # 保留个体差异
        diff = x * gate


        # token relation
        diff = diff + self.self_attn(
            self.norm1(diff)
        )

        diff = diff + self.ffn(
            self.norm2(diff)
        )

        return diff

class ModalEnhExtractor(nn.Module):
    def __init__(self, dim: int, dropout: float = 0.):
        super().__init__()
        self.self_attn = Attention(dim, heads=8, dropout=dropout)
        self.norm1 = nn.LayerNorm(dim)
        self.ffn = FeedForward(dim, mlp_dim=dim*4, dropout=dropout)
        self.norm2 = nn.LayerNorm(dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        h_attn = self.self_attn(self.norm1(h)) + h
        h_enh = self.ffn(self.norm2(h_attn)) + h_attn
        return self.dropout(h_enh)

class MultiInteractionFusion(nn.Module):
    def __init__(self, dim: int, dropout: float = 0.):
        super().__init__()
        self.attn = Attention(dim, heads=8, dropout=dropout)
        self.norm = nn.LayerNorm(dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, h1: torch.Tensor, h2: torch.Tensor) -> torch.Tensor:
        fused = h1 + h2
        fused = self.attn(self.norm(fused)) + fused
        return self.dropout(fused)

class PairDeCommonExtractor(nn.Module):

    def __init__(self, dim, dropout=0.1):
        super().__init__()

        self.fusion = nn.Sequential(
            nn.Linear(dim * 2, dim),
            nn.LayerNorm(dim),
            nn.GELU()
        )

        # 公共信息估计
        self.common_proj = nn.Linear(dim, dim)

        # 自适应去公共系数
        self.alpha_proj = nn.Linear(dim, dim)

        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 4, dim)
        )

        self.dropout = nn.Dropout(dropout)

    def forward(self, x1, x2, third):

        # Pair Feature
        pair = self.fusion(torch.cat([x1, x2], dim=-1))

        # Common Estimation
        common = pair * torch.sigmoid(self.common_proj(third))

        # Similarity
        sim = F.cosine_similarity(
            F.normalize(pair, dim=-1),
            F.normalize(common, dim=-1),
            dim=-1
        ).unsqueeze(-1)

        # Adaptive coefficient
        alpha = torch.sigmoid(self.alpha_proj(pair))

        # Purification
        purified = pair - alpha * sim * common

        purified = self.dropout(purified)

        purified = purified + self.ffn(purified)

        return purified
      
class NineFeatureFusion(nn.Module):
    def __init__(self, dim: int, dropout: float = 0.):
        super().__init__()
        self.feat_attn = nn.Linear(dim, 9)
        self.softmax = nn.Softmax(dim=-1)
        self.proj = nn.Linear(dim, dim)
        self.norm = nn.LayerNorm(dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, feat_list: List[torch.Tensor]) -> torch.Tensor:
        feat_list = [F.layer_norm(feat, feat.shape[-1]) for feat in feat_list]
        feat_stack = torch.stack(feat_list, dim=-1)

        attn_weights = self.softmax(self.feat_attn(feat_stack.transpose(2, 3)).squeeze(2))
        fused = (feat_stack * attn_weights.unsqueeze(2)).sum(-1)

        fused = self.norm(self.proj(fused))
        return self.dropout(fused)

class FullCustomCrossAttention(nn.Module):

    def __init__(
        self,
        dim: int,
        heads: int = 8,
        dim_head: int = 64,
        dropout: float = 0.1
    ):
        super().__init__()

        inner_dim = heads * dim_head

        self.dim = dim
        self.heads = heads
        self.dim_head = dim_head
        self.scale = dim_head ** -0.5


        # ==================================================
        # Query
        # Diff features generate personalized queries
        # ==================================================

        self.query_proj = nn.Sequential(
            nn.Linear(3 * dim, dim),
            nn.LayerNorm(dim),
            nn.GELU(),
            nn.Linear(dim, inner_dim)
        )


        # ==================================================
        # Key
        # Original modalities provide semantic anchors
        # ==================================================

        self.key_fusion = nn.Sequential(
            nn.Linear(3 * dim, dim),
            nn.LayerNorm(dim),
            nn.GELU()
        )


        self.key_proj = nn.Linear(
            dim,
            inner_dim,
            bias=False
        )


        # ==================================================
        # Adaptive modality weighting
        # ==================================================

        self.modal_score = nn.Sequential(
            nn.Linear(dim,1)
        )


        # ==================================================
        # High level value
        # Diff + DeCommon
        # ==================================================

        self.high_value = nn.Sequential(
            nn.Linear(
                6 * dim,
                dim
            ),
            nn.LayerNorm(dim),
            nn.GELU()
        )


        self.high_proj = nn.Linear(
            dim,
            inner_dim,
            bias=False
        )



        # ==================================================
        # Low level value
        # Enhancement
        # ==================================================

        self.low_value = nn.Sequential(
            nn.Linear(
                3 * dim,
                dim
            ),
            nn.LayerNorm(dim),
            nn.GELU()
        )


        self.low_proj = nn.Linear(
            dim,
            inner_dim,
            bias=False
        )


        # ==================================================
        # Hierarchical gate
        # ==================================================

        self.level_gate = nn.Sequential(
            nn.Linear(
                inner_dim,
                inner_dim//2
            ),
            nn.GELU(),
            nn.Linear(
                inner_dim//2,
                1
            ),
            nn.Sigmoid()
        )


        # ==================================================
        # output
        # ==================================================

        self.out_proj = nn.Sequential(
            nn.Linear(
                inner_dim,
                dim
            ),
            nn.Dropout(dropout)
        )


        self.norm = nn.LayerNorm(dim)

        self.dropout = nn.Dropout(dropout)



    def forward(
        self,
        h_t_diff,
        h_a_diff,
        h_v_diff,

        h_t,
        h_a,
        h_v,

        h_t_enh,
        h_a_enh,
        h_v_enh,

        ta_decommon,
        tv_decommon,
        av_decommon
    ):


        B,N,D = h_t_diff.shape


        # ==================================================
        # 1. Query from difference information
        # ==================================================

        q_input = torch.cat(
            [
                h_t_diff,
                h_a_diff,
                h_v_diff
            ],
            dim=-1
        )


        q = self.query_proj(q_input)



        # ==================================================
        # 2. Key from original modality semantics
        # ==================================================

        modal = torch.cat(
            [
                h_t,
                h_a,
                h_v
            ],
            dim=-1
        )


        k = self.key_fusion(modal)

        k = self.key_proj(k)



        # ==================================================
        # 3. Value
        # ==================================================

        high = torch.cat(
            [
                h_t_diff,
                h_a_diff,
                h_v_diff,
                ta_decommon,
                tv_decommon,
                av_decommon
            ],
            dim=-1
        )


        high = self.high_proj(
            self.high_value(high)
        )



        low = torch.cat(
            [
                h_t_enh,
                h_a_enh,
                h_v_enh
            ],
            dim=-1
        )


        low = self.low_proj(
            self.low_value(low)
        )



        # ==================================================
        # Multi-head
        # ==================================================

        q = rearrange(
            q,
            'b n (h d)->b h n d',
            h=self.heads
        )

        k = rearrange(
            k,
            'b n (h d)->b h n d',
            h=self.heads
        )


        high = rearrange(
            high,
            'b n (h d)->b h n d',
            h=self.heads
        )


        low = rearrange(
            low,
            'b n (h d)->b h n d',
            h=self.heads
        )


        # ==================================================
        # Cross Attention
        # ==================================================

        attn = torch.matmul(
            q,
            k.transpose(-1,-2)
        )

        attn = attn * self.scale


        attn = F.softmax(
            attn,
            dim=-1
        )

        attn = self.dropout(attn)



        high_out = torch.matmul(
            attn,
            high
        )


        low_out = torch.matmul(
            attn,
            low
        )



        # ==================================================
        # Hierarchical Fusion
        # ==================================================

        q_merge = rearrange(
            q,
            'b h n d -> b n (h d)'
        )


        gate = self.level_gate(q_merge)


        gate = repeat(
            gate,
            'b n 1 -> b h n 1',
            h=self.heads
        )



        out = (
            gate * high_out
            +
            (1-gate) * low_out
        )



        out = rearrange(
            out,
            'b h n d -> b n (h d)'
        )



        out = self.out_proj(out)



        # ==================================================
        # Residual preserve difference
        # ==================================================

        out = self.norm(
            out + h_t_diff
        )


        return out

class PreNorm(nn.Module):
    def __init__(self, dim: int, fn):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fn = fn

    def forward(self, *args, **kwargs):
        normed_args = []
        for arg in args:
            if isinstance(arg, torch.Tensor) and arg.dim() == 3:
                normed_args.append(self.norm(arg))
            else:
                normed_args.append(arg)
        return self.fn(*normed_args, **kwargs)

class AdaptiveSeqAlign(nn.Module):
    def __init__(self, target_len: int):
        super().__init__()
        self.target_len = target_len

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[1] == self.target_len:
            return x
        return F.interpolate(x.transpose(1, 2), size=self.target_len, mode='linear').transpose(1, 2)

class MultiStagePredictionGuider(nn.Module):
    def __init__(
        self,
        dim: int,
        num_stages: int = 3,
        dropout: float = 0.,
        use_grad_refine: bool = True,
        max_weight_delta: float = 0.10,
        temperature: float = 2.0
    ):
        super().__init__()
        self.dim = dim
        self.num_stages = num_stages
        self.use_grad_refine = use_grad_refine
        self.max_weight_delta = max_weight_delta
        self.temperature = temperature

        # ---------------------------------------------------------
        # 1) 统一特征投影
        # ---------------------------------------------------------
        self.feat_proj = nn.Sequential(
            nn.Linear(dim, dim),
            nn.LayerNorm(dim)
        )

        # ---------------------------------------------------------
        # 2) 可学习全局先验权重
        # ---------------------------------------------------------
        self.init_weights = nn.Parameter(torch.ones(4) / 4)

        # ---------------------------------------------------------
        # 3) 样本级动态权重生成器（train/test 都能用）
        # 输入：concat([enh, diff, mod, fused]) -> [B, 4]
        # ---------------------------------------------------------
        hidden = max(dim // 2, 32)
        self.weight_generator = nn.Sequential(
            nn.Linear(dim * 4, dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, 4)
        )

        # ---------------------------------------------------------
        # 4) stage-aware 权重微调器
        # 输入：weighted_feat + stage_emb + 3种交互项 = 5 * dim
        # 输出：4维logits增量
        # ---------------------------------------------------------
        self.stage_emb = nn.Embedding(num_stages, dim)
        self.stage_weight_refiner = nn.Sequential(
            nn.Linear(dim * 5, dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim, 4)
        )

        # ---------------------------------------------------------
        # 5) 预测头
        # ---------------------------------------------------------
        self.pred_head = nn.Sequential(
            nn.Linear(dim, dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim // 2, 1)
        )

    # =========================================================
    # 基础动态权重（测试也可用）
    # =========================================================
    def _compute_base_weights(self, enh, diff, mod, fused):
        """
        enh/diff/mod/fused: [B, D]
        return: [B, 4]
        """
        concat_feat = torch.cat([enh, diff, mod, fused], dim=-1)  # [B, 4D]
        dyn_logits = self.weight_generator(concat_feat)           # [B, 4]

        prior = self.init_weights.unsqueeze(0).expand(concat_feat.size(0), -1)  # [B, 4]
        logits = dyn_logits + prior
        weights = F.softmax(logits / self.temperature, dim=-1)
        return weights

    # =========================================================
    # stage-aware 权重微调（train/test 都可用）
    # =========================================================
    def _refine_weights_by_stage(self, features, weights, stage_idx):
        """
        features: [B, 4, D]
        weights : [B, 4]
        return  : [B, 4]
        """
        B, _, D = features.shape

        weighted_feat = torch.sum(features * weights.unsqueeze(-1), dim=1)  # [B, D]

        stage_ids = torch.full((B,), stage_idx, dtype=torch.long, device=features.device)
        stage_vec = self.stage_emb(stage_ids)  # [B, D]

        refiner_in = torch.cat(
            [
                weighted_feat,
                stage_vec,
                weighted_feat - stage_vec,
                weighted_feat * stage_vec,
                weighted_feat + stage_vec
            ],
            dim=-1
        )  # [B, 5D]

        delta_logits = self.stage_weight_refiner(refiner_in)  # [B, 4]
        new_weights = F.softmax(weights + delta_logits, dim=-1)
        return new_weights

    # =========================================================
    # 训练时基于梯度的 refinement（保留你的核心思想）
    # =========================================================
    def _grad_refine_weights(self, weights, enh, diff, mod, fused, pred, label):
        """
        weights: [B, 4]
        pred   : [B, 1]
        label  : [B, 1] or [B]
        """
        if label.dim() == 1:
            label = label.unsqueeze(-1)

        loss = F.mse_loss(pred, label)

        feat_grads = torch.autograd.grad(
            loss,
            [enh,diff,mod,fused],
            retain_graph=True,
            create_graph=False
        )
        feat_grads = [
            g if g is not None else torch.zeros_like(f)
            for g, f in zip(feat_grads, [enh, diff, mod, fused])
        ]
        feat_grads = torch.stack(feat_grads, dim=1)  # [B, 4, D]

        grad_norm = torch.norm(feat_grads, dim=-1)   # [B, 4]
        grad_norm = grad_norm / (grad_norm.sum(dim=1, keepdim=True) + 1e-8)

        # 梯度越小，说明该分支当前更稳定/更可靠，适当提高权重
        weight_coeff = torch.exp(
            -grad_norm
        )
        new_weights = weights * weight_coeff
        new_weights = F.softmax(new_weights, dim=-1)

        # 限制每一步更新幅度，避免 collapse
        weight_delta = new_weights - weights
        weight_delta = torch.clamp(
            weight_delta,
            min=-self.max_weight_delta,
            max=self.max_weight_delta
        )
        weights = weights + weight_delta
        weights = F.softmax(weights, dim=-1)

        return weights, loss

    # =========================================================
    # forward
    # =========================================================
    def forward(
        self,
        fused_cross_feat: torch.Tensor,
        enh_feat: torch.Tensor,
        diff_feat: torch.Tensor,
        mod_feat: torch.Tensor,
        label: Optional[torch.Tensor] = None
    ) -> Dict[str, torch.Tensor]:

        # ---------------------------------------------------------
        # 1) 特征投影
        # ---------------------------------------------------------
        enh = self.feat_proj(enh_feat)
        diff = self.feat_proj(diff_feat)
        mod = self.feat_proj(mod_feat)
        fused = self.feat_proj(fused_cross_feat)

        # 顺序固定：Enh / Diff / Mod / Fused
        features = torch.stack([enh, diff, mod, fused], dim=1)  # [B, 4, D]

        # ---------------------------------------------------------
        # 2) 初始化：样本级动态权重（train/test 通用）
        # ---------------------------------------------------------
        weights = self._compute_base_weights(enh, diff, mod, fused)  # [B, 4]

        stage_preds = []
        stage_losses = []
        stage_weights_record = []

        # ---------------------------------------------------------
        # 3) 多阶段预测
        # ---------------------------------------------------------
        for stage in range(self.num_stages):
            # (a) stage-aware 微调（测试也能执行）
            weights = self._refine_weights_by_stage(features, weights, stage)

            # (b) 当前阶段预测
            weighted_feat = torch.sum(features * weights.unsqueeze(-1), dim=1)  # [B, D]
            pred = self.pred_head(weighted_feat)  # [B, 1]

            stage_preds.append(pred)
            stage_weights_record.append(weights)

            # (c) 训练时做梯度 refinement
            if self.training and label is not None and self.use_grad_refine:
                weights, stage_loss = self._grad_refine_weights(
                    weights, enh, diff, mod, fused, pred, label
                )
                stage_losses.append(stage_loss)

            # (d) 如果不做梯度 refinement，但训练时仍然记录监督损失
            elif self.training and label is not None:
                if label.dim() == 1:
                    stage_loss = F.mse_loss(pred, label.unsqueeze(-1))
                else:
                    stage_loss = F.mse_loss(pred, label)
                stage_losses.append(stage_loss)

        # ---------------------------------------------------------
        # 4) 最终输出
        # ---------------------------------------------------------
        if self.training:
            final_pred = stage_preds[-1]
            final_weights = stage_weights_record[-1]
        else:
            # 推理时更稳一点：预测取多阶段平均，权重也取多阶段平均
            final_pred = torch.mean(torch.stack(stage_preds, dim=0), dim=0)           # [B, 1]
            final_weights = torch.mean(torch.stack(stage_weights_record, dim=0), dim=0)  # [B, 4]

        # ---------------------------------------------------------
        # 5) 多阶段损失
        # ---------------------------------------------------------
        total_loss = None
        if self.training and len(stage_losses) > 0:
            stage_coeff = torch.linspace(
                0.1, 0.9, steps=self.num_stages, device=features.device
            )
            stage_coeff = stage_coeff / stage_coeff.sum()
            total_loss = sum(w * l for w, l in zip(stage_coeff, stage_losses))

        return {
            'final_pred': final_pred,
            'stage_preds': stage_preds,
            'final_weights': final_weights,   # [B, 4] -> Enh / Diff / Mod / Fused
            'total_loss': total_loss
        }


class IntraModalMMILoss(nn.Module):
    """
    Intra-modal MMI:
    对齐同一模态内的 global representation 和 local token representations

    输入:
        global_feat: [B, D]
        local_feat : [B, L, D]

    核心改动:
    1) 不要求 BaseModel 先把 local mean 掉，保留 token 级别信息
    2) 用 sample-level token aggregation 构造正样本
    3) 对称 InfoNCE（global->local, local->global）
    4) 数值更稳定
    """
    def __init__(self, temperature: float = 0.1, name: str = "intra", debug: bool = False):
        super().__init__()
        self.temp = temperature
        self.ce = nn.CrossEntropyLoss()
        self.name = name
        self.debug = debug

    def forward(
        self,
        global_feat: torch.Tensor,
        local_feat: torch.Tensor
    ) -> torch.Tensor:
        """
        global_feat : [B, D]
        local_feat  : [B, L, D]
        """

        # 1. token -> sample
        local_summary = local_feat.mean(dim=1)        # [B, D]

        # 2. normalize
        global_feat = F.normalize(global_feat, dim=-1, eps=1e-8)
        local_summary = F.normalize(local_summary, dim=-1, eps=1e-8)

        # 3. similarity matrix
        logits = torch.matmul(global_feat, local_summary.t()) / self.temp

        # 数值稳定性检查（建议保留）
        if self.training:
            if torch.isnan(logits).any():
                raise RuntimeError(f"[{self.name}] logits contains NaN")
            if torch.isinf(logits).any():
                raise RuntimeError(f"[{self.name}] logits contains Inf")

        labels = torch.arange(logits.size(0), device=logits.device)

        # 4. Symmetric InfoNCE
        loss_g2l = self.ce(logits, labels)
        loss_l2g = self.ce(logits.t(), labels)

        loss = 0.5 * (loss_g2l + loss_l2g)

        if self.training:
            if torch.isnan(loss):
                raise RuntimeError(f"[{self.name}] loss is NaN")

        if self.debug and self.training:
            with torch.no_grad():
                self._debug_print(
                    global_feat,
                    local_summary,
                    logits,
                    prefix=self.name
                )

        return loss

    def _debug_print(self, feat1, feat2, logits, prefix="IntraMMI"):
        B = logits.size(0)
        diag = logits.diag()
        off_diag = logits[~torch.eye(B, dtype=torch.bool, device=logits.device)]

        pred_row = logits.argmax(dim=1)
        pred_col = logits.argmax(dim=0)
        labels = torch.arange(B, device=logits.device)

        row_acc = (pred_row == labels).float().mean().item()
        col_acc = (pred_col == labels).float().mean().item()

        print(f"\n[{prefix}] ===============================")
        print(f"[{prefix}] batch={B}, temp={self.temp}")
        print(f"[{prefix}] feat1 shape={tuple(feat1.shape)}, feat2 shape={tuple(feat2.shape)}")
        print(f"[{prefix}] feat1 mean={feat1.mean().item():.4f}, std={feat1.std().item():.4f}")
        print(f"[{prefix}] feat2 mean={feat2.mean().item():.4f}, std={feat2.std().item():.4f}")
        print(f"[{prefix}] logits mean={logits.mean().item():.4f}, std={logits.std().item():.4f}")
        print(f"[{prefix}] diag mean={diag.mean().item():.4f}, off_diag mean={off_diag.mean().item():.4f}")
        print(f"[{prefix}] gap(diag-off)={(diag.mean() - off_diag.mean()).item():.4f}")
        print(f"[{prefix}] row_top1_acc={row_acc:.4f}, col_top1_acc={col_acc:.4f}")
        print(f"[{prefix}] has_nan={torch.isnan(logits).any().item()}, has_inf={torch.isinf(logits).any().item()}")
        print(f"[{prefix}] =================================\n")


class InterModalMMILoss(nn.Module):
    """
    Inter-modal MMI:
    对齐不同模态之间的全局表示

    输入:
        feat1: [B, D]
        feat2: [B, D]
    """

    def __init__(self, temperature: float = 0.1,
                 name: str = "inter",
                 debug: bool = False):
        super().__init__()
        self.temp = temperature
        self.ce = nn.CrossEntropyLoss()
        self.name = name
        self.debug = debug

    def forward(
        self,
        feat1: torch.Tensor,
        feat2: torch.Tensor
    ) -> torch.Tensor:

        # 1. normalize
        feat1 = F.normalize(feat1, dim=-1, eps=1e-8)
        feat2 = F.normalize(feat2, dim=-1, eps=1e-8)

        # 2. similarity matrix
        logits = torch.matmul(feat1, feat2.t()) / self.temp

        # 数值稳定检查
        if self.training:
            if torch.isnan(logits).any():
                raise RuntimeError(f"[{self.name}] logits contains NaN")
            if torch.isinf(logits).any():
                raise RuntimeError(f"[{self.name}] logits contains Inf")

        labels = torch.arange(logits.size(0), device=logits.device)

        # 3. Symmetric InfoNCE
        loss_12 = self.ce(logits, labels)
        loss_21 = self.ce(logits.t(), labels)

        loss = 0.5 * (loss_12 + loss_21)

        if self.training:
            if torch.isnan(loss):
                raise RuntimeError(f"[{self.name}] loss is NaN")

        return loss

    def _debug_print(self, feat1, feat2, logits, prefix="InterMMI"):
        B = logits.size(0)
        diag = logits.diag()
        off_diag = logits[~torch.eye(B, dtype=torch.bool, device=logits.device)]

        pred_row = logits.argmax(dim=1)
        pred_col = logits.argmax(dim=0)
        labels = torch.arange(B, device=logits.device)

        row_acc = (pred_row == labels).float().mean().item()
        col_acc = (pred_col == labels).float().mean().item()

        print(f"\n[{prefix}] ===============================")
        print(f"[{prefix}] batch={B}, temp={self.temp}")
        print(f"[{prefix}] feat1 shape={tuple(feat1.shape)}, feat2 shape={tuple(feat2.shape)}")
        print(f"[{prefix}] feat1 mean={feat1.mean().item():.4f}, std={feat1.std().item():.4f}")
        print(f"[{prefix}] feat2 mean={feat2.mean().item():.4f}, std={feat2.std().item():.4f}")
        print(f"[{prefix}] logits mean={logits.mean().item():.4f}, std={logits.std().item():.4f}")
        print(f"[{prefix}] diag mean={diag.mean().item():.4f}, off_diag mean={off_diag.mean().item():.4f}")
        print(f"[{prefix}] gap(diag-off)={(diag.mean() - off_diag.mean()).item():.4f}")
        print(f"[{prefix}] row_top1_acc={row_acc:.4f}, col_top1_acc={col_acc:.4f}")
        print(f"[{prefix}] has_nan={torch.isnan(logits).any().item()}, has_inf={torch.isinf(logits).any().item()}")
        print(f"[{prefix}] =================================\n")

class DeCommonMMILoss(nn.Module):
    """
    De-common MMI:
    使去公共特征与对应标签保持一致，
    不同样本作为负样本进行InfoNCE学习。
    """

    def __init__(
        self,
        temperature: float = 0.2,
        dim: int = 256,
        debug: bool = False
    ):
        super().__init__()

        self.tau = temperature
        self.debug = debug
        self.ce = nn.CrossEntropyLoss()

        self.label_proj = nn.Sequential(
            nn.Linear(1, 64),
            nn.GELU(),
            nn.Linear(64, dim)
        )

    def forward(
        self,
        decommon_feat: torch.Tensor,
        label: torch.Tensor
    ) -> torch.Tensor:

        B = decommon_feat.size(0)

        if label.dim() == 1:
            label = label.unsqueeze(-1)

        # Label embedding
        label_feat = self.label_proj(label)

        # Normalize
        decommon_feat = F.normalize(
            decommon_feat,
            dim=-1,
            eps=1e-8
        )

        label_feat = F.normalize(
            label_feat,
            dim=-1,
            eps=1e-8
        )

        # Similarity matrix
        logits = torch.matmul(
            decommon_feat,
            label_feat.t()
        ) / self.tau

        if self.training:
            if torch.isnan(logits).any():
                raise RuntimeError("DeCommon logits contains NaN")

            if torch.isinf(logits).any():
                raise RuntimeError("DeCommon logits contains Inf")

        labels = torch.arange(
            B,
            device=decommon_feat.device
        )

        loss1 = self.ce(logits, labels)
        loss2 = self.ce(logits.t(), labels)

        loss = 0.5 * (loss1 + loss2)

        if self.training:
            if torch.isnan(loss):
                raise RuntimeError("DeCommon loss is NaN")

        return loss

class BaseModel(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.args = args
        self.device = args.device if hasattr(args, 'device') else torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.dim = args.dst_embedding_dim if hasattr(args, 'dst_embedding_dim') else 256
        self.dropout = args.dropout if hasattr(args, 'dropout') else 0.1
        self.target_seq_len = args.target_seq_len if hasattr(args, 'target_seq_len') else 32
        self.mmi_weight = args.mmi_weight if hasattr(args, 'mmi_weight') else 0.05
        self.mmi_tau = args.mmi_tau if hasattr(args, 'mmi_tau') else 0.1

        # ===== MMI子项权重 =====
        self.intra_weight = getattr(args, 'intra_weight', 1.0)
        self.inter_weight = getattr(args, 'inter_weight', 0.4)
        self.decommon_weight = getattr(args, 'decommon_weight', 0.8)

        self.cls_token = nn.Parameter(torch.randn(1, 1, self.dim))
        self.seq_align = AdaptiveSeqAlign(self.target_seq_len)
        self.weight_dropout = nn.Dropout(self.dropout)

        # =========================
        # 单模态嵌入
        # =========================
        self.embedding_t = self._build_embedding(
            args.text_dim if hasattr(args, 'text_dim') else 128, args
        )
        self.embedding_a = self._build_embedding(
            args.audio_dim if hasattr(args, 'audio_dim') else 128, args
        )
        self.embedding_v = self._build_embedding(
            args.video_dim if hasattr(args, 'video_dim') else 128, args
        )

        # =========================
        # diff / enh / decommon
        # =========================
        self.diff_extractor_t = ModalDiffExtractor(self.dim, dropout=self.dropout)
        self.diff_extractor_a = ModalDiffExtractor(self.dim, dropout=self.dropout)
        self.diff_extractor_v = ModalDiffExtractor(self.dim, dropout=self.dropout)

        self.enh_extractor_t = ModalEnhExtractor(self.dim, self.dropout)
        self.enh_extractor_a = ModalEnhExtractor(self.dim, self.dropout)
        self.enh_extractor_v = ModalEnhExtractor(self.dim, self.dropout)

        self.av_fusion = MultiInteractionFusion(self.dim, self.dropout)
        self.tv_fusion = MultiInteractionFusion(self.dim, self.dropout)
        self.ta_fusion = MultiInteractionFusion(self.dim, self.dropout)

        self.ta_pipeline = PairDeCommonExtractor(self.dim, self.dropout)
        self.tv_pipeline = PairDeCommonExtractor(self.dim, self.dropout)
        self.av_pipeline = PairDeCommonExtractor(self.dim, self.dropout)

        # =========================
        # Personality Module
        # =========================
        self.personality_module = PersonalityModule(
            input_dim=self.dim,
            max_prototypes=8
        )

        # =========================
        # MMI projection heads
        # =========================
        # intra: global/local 分别投影
        self.intra_global_proj_t = nn.Sequential(
            nn.Linear(self.dim, self.dim),
            nn.LayerNorm(self.dim),
            nn.GELU(),
            nn.Linear(self.dim, self.dim)
        )
        self.intra_global_proj_a = nn.Sequential(
            nn.Linear(self.dim, self.dim),
            nn.LayerNorm(self.dim),
            nn.GELU(),
            nn.Linear(self.dim, self.dim)
        )
        self.intra_global_proj_v = nn.Sequential(
            nn.Linear(self.dim, self.dim),
            nn.LayerNorm(self.dim),
            nn.GELU(),
            nn.Linear(self.dim, self.dim)
        )

        self.intra_local_proj_t = nn.Sequential(
            nn.Linear(self.dim, self.dim),
            nn.LayerNorm(self.dim),
            nn.GELU(),
            nn.Linear(self.dim, self.dim)
        )
        self.intra_local_proj_a = nn.Sequential(
            nn.Linear(self.dim, self.dim),
            nn.LayerNorm(self.dim),
            nn.GELU(),
            nn.Linear(self.dim, self.dim)
        )
        self.intra_local_proj_v = nn.Sequential(
            nn.Linear(self.dim, self.dim),
            nn.LayerNorm(self.dim),
            nn.GELU(),
            nn.Linear(self.dim, self.dim)
        )

        # inter: 跨模态统一投影空间
        self.inter_proj_t = nn.Sequential(
            nn.Linear(self.dim, self.dim),
            nn.LayerNorm(self.dim),
            nn.GELU(),
            nn.Linear(self.dim, self.dim)
        )
        self.inter_proj_a = nn.Sequential(
            nn.Linear(self.dim, self.dim),
            nn.LayerNorm(self.dim),
            nn.GELU(),
            nn.Linear(self.dim, self.dim)
        )
        self.inter_proj_v = nn.Sequential(
            nn.Linear(self.dim, self.dim),
            nn.LayerNorm(self.dim),
            nn.GELU(),
            nn.Linear(self.dim, self.dim)
        )

        # =========================
        # MMI losses
        # =========================
        self.debug_mmi = getattr(args, 'debug_mmi', False)

        self.intra_mmi_t = IntraModalMMILoss(
            temperature=self.mmi_tau, name="Intra-T", debug=self.debug_mmi
        )
        self.intra_mmi_a = IntraModalMMILoss(
            temperature=self.mmi_tau, name="Intra-A", debug=self.debug_mmi
        )
        self.intra_mmi_v = IntraModalMMILoss(
            temperature=self.mmi_tau, name="Intra-V", debug=self.debug_mmi
        )

        self.inter_mmi_ta = InterModalMMILoss(
            temperature=self.mmi_tau, name="Inter-TA", debug=self.debug_mmi
        )
        self.inter_mmi_tv = InterModalMMILoss(
            temperature=self.mmi_tau, name="Inter-TV", debug=self.debug_mmi
        )
        self.inter_mmi_av = InterModalMMILoss(
            temperature=self.mmi_tau, name="Inter-AV", debug=self.debug_mmi
        )

        self.decommon_mmi = DeCommonMMILoss(
            temperature=self.mmi_tau, dim=self.dim
        )

        # =========================
        # 简化融合层
        # =========================
        self.cross_attention_fusion = FullCustomCrossAttention(
            dim=self.dim,
            heads=8,
            dim_head=64,
            dropout=self.dropout
        )

        # =========================
        # 预测模块
        # =========================
        self.pred_guider = MultiStagePredictionGuider(
            dim=self.dim,
            num_stages=args.num_pred_stages if hasattr(args, 'num_pred_stages') else 3,
            dropout=self.dropout
        )

    # =========================================================
    # 基础构建
    # =========================================================
    def _build_embedding(self, input_dim: int, args) -> nn.Sequential:
        return nn.Sequential(
            nn.Linear(input_dim, self.dim),
            nn.LayerNorm(self.dim),
            self._build_transformer(
                dim=self.dim,
                depth=args.embedding_depth if hasattr(args, 'embedding_depth') else 2,
                heads=args.embedding_heads if hasattr(args, 'embedding_heads') else 8,
                mlp_dim=args.mlp_dim if hasattr(args, 'mlp_dim') else self.dim * 4,
                dropout=self.dropout
            )
        )

    def _build_transformer(self, dim: int, depth: int, heads: int, mlp_dim: int, dropout: float) -> nn.Module:
        class TransformerLayer(nn.Module):
            def __init__(self, dim, heads, mlp_dim, dropout):
                super().__init__()
                self.attn_block = PreNorm(dim, Attention(dim, heads=heads, dropout=dropout))
                self.ff_block = PreNorm(dim, FeedForward(dim, mlp_dim, dropout=dropout))

            def forward(self, x):
                x = self.attn_block(x) + x
                x = self.ff_block(x) + x
                return x

        layers = [TransformerLayer(dim, heads, mlp_dim, dropout) for _ in range(depth)]
        return nn.Sequential(*layers)

    def _embed_modal(self, x: Optional[torch.Tensor], embed_module: nn.Sequential, cls_token: torch.Tensor) -> torch.Tensor:
        B = cls_token.shape[0]
        if x is None:
            return torch.zeros(B, self.target_seq_len, self.dim, device=self.device)
        x = embed_module(x)
        x = torch.cat([cls_token, x], dim=1)
        x = self.seq_align(x)
        return x

    def _calc_weight(self, enh_feat: torch.Tensor, raw_feat: torch.Tensor) -> torch.Tensor:
        enh_feat_norm = F.normalize(enh_feat, p=2, dim=-1)
        raw_feat_norm = F.normalize(raw_feat, p=2, dim=-1)
        sim = (enh_feat_norm * raw_feat_norm).sum(dim=-1, keepdim=True)
        sim = sim * 3.0
        weight = torch.sigmoid(sim)
        weight = self.weight_dropout(weight)
        weight = weight / (weight.mean(dim=1, keepdim=True) + 1e-8)
        return weight

    # =========================================================
    # MMI 特征构造
    # =========================================================
    def _build_global_local_pair(
        self,
        h: torch.Tensor,
        global_proj: nn.Module,
        local_proj: nn.Module
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        h: [B, L, D]
        return:
            global_feat: [B, D]
            local_feat : [B, L-1, D]
        """
        cls_feat = h[:, 0]             # [B, D]
        local_feat = h[:, 1:]          # [B, L-1, D]

        # 用 local summary 增强 global，而不是只依赖 cls
        local_summary = local_feat.mean(dim=1)
        global_feat = cls_feat + local_summary
        global_feat = global_proj(global_feat)

        # local token 序列单独投影
        local_feat = local_proj(local_feat)
        return global_feat, local_feat

    def _build_inter_feat(self, h: torch.Tensor, proj: nn.Module) -> torch.Tensor:
        """
        构造跨模态对齐特征:
        feat = proj(cls + mean(local))
        """
        cls_feat = h[:, 0]
        local_mean = h[:, 1:].mean(dim=1)
        feat = cls_feat + local_mean
        feat = proj(feat)
        return feat

    # =========================================================
    # forward
    # =========================================================
    def forward(
        self,
        text: Optional[torch.Tensor] = None,
        audio: Optional[torch.Tensor] = None,
        video: Optional[torch.Tensor] = None,
        label: Optional[torch.Tensor] = None
    ) -> Dict[str, torch.Tensor]:

        B = text.shape[0] if text is not None else (audio.shape[0] if audio is not None else video.shape[0])
        cls_token = repeat(self.cls_token, '1 1 d -> b 1 d', b=B).to(self.device)

        # =========================
        # 1) 模态编码
        # =========================
        h_t = self._embed_modal(text, self.embedding_t, cls_token)
        h_a = self._embed_modal(audio, self.embedding_a, cls_token)
        h_v = self._embed_modal(video, self.embedding_v, cls_token)

        # =========================
        # 2) Personality 注入（当前只改 text）
        # =========================
        h_t, p, proto = self.personality_module(h_t, h_a, h_v)

        # =========================
        # 3) MMI：先算，避免后面 diff/enh 干扰 MMI 学习
        # =========================
        intra_mmi_loss = torch.tensor(0.0, device=self.device)
        inter_mmi_loss = torch.tensor(0.0, device=self.device)

        if self.training:
            # ---------- Intra ----------
            t_global, t_local = self._build_global_local_pair(
                h_t, self.intra_global_proj_t, self.intra_local_proj_t
            )
            a_global, a_local = self._build_global_local_pair(
                h_a, self.intra_global_proj_a, self.intra_local_proj_a
            )
            v_global, v_local = self._build_global_local_pair(
                h_v, self.intra_global_proj_v, self.intra_local_proj_v
            )

            intra_t = self.intra_mmi_t(t_global, t_local)
            intra_a = self.intra_mmi_a(a_global, a_local)
            intra_v = self.intra_mmi_v(v_global, v_local)
            intra_mmi_loss = (intra_t + intra_a + intra_v) / 3.0

            # ---------- Inter ----------
            t_inter = self._build_inter_feat(h_t, self.inter_proj_t)
            a_inter = self._build_inter_feat(h_a, self.inter_proj_a)
            v_inter = self._build_inter_feat(h_v, self.inter_proj_v)

            inter_ta = self.inter_mmi_ta(t_inter, a_inter)
            inter_tv = self.inter_mmi_tv(t_inter, v_inter)
            inter_av = self.inter_mmi_av(a_inter, v_inter)
            inter_mmi_loss = (inter_ta + inter_tv + inter_av) / 3.0

        # =========================
        # 4) 去公共特征
        # =========================
        ta_decommon = self.ta_pipeline(h_t, h_a, h_v)
        tv_decommon = self.tv_pipeline(h_t, h_v, h_a)
        av_decommon = self.av_pipeline(h_a, h_v, h_t)

        ta_decommon = self.seq_align(ta_decommon)
        tv_decommon = self.seq_align(tv_decommon)
        av_decommon = self.seq_align(av_decommon)

        # =========================
        # 5) decommon MMI
        # =========================
        decommon_mmi_loss = torch.tensor(0.0, device=self.device)
        if self.training and label is not None:
            decommon_feats = [
                ta_decommon[:, 0],
                tv_decommon[:, 0],
                av_decommon[:, 0]
            ]
            for feat in decommon_feats:
                decommon_mmi_loss = decommon_mmi_loss + self.decommon_mmi(feat, label)
            decommon_mmi_loss = decommon_mmi_loss / 3.0

        # =========================
        # 6) 模态对参考特征
        # =========================
        a_v_ref = self.av_fusion(h_a, h_v)
        t_v_ref = self.tv_fusion(h_t, h_v)
        t_a_ref = self.ta_fusion(h_t, h_a)

        # =========================
        # 7) diff 特征
        # =========================
        h_t_diff = self.diff_extractor_t(h_t, a_v_ref)
        h_a_diff = self.diff_extractor_a(h_a, t_v_ref)
        h_v_diff = self.diff_extractor_v(h_v, t_a_ref)

        # =========================
        # 8) enh 特征
        # =========================
        h_t_enh = self.enh_extractor_t(h_t)
        h_a_enh = self.enh_extractor_a(h_a)
        h_v_enh = self.enh_extractor_v(h_v)

        w_t = self._calc_weight(h_t_enh, h_t)
        w_a = self._calc_weight(h_a_enh, h_a)
        w_v = self._calc_weight(h_v_enh, h_v)

        h_t_enh = h_t_enh * w_t
        h_a_enh = h_a_enh * w_a
        h_v_enh = h_v_enh * w_v

        # =========================
        # 9) 兜底
        # =========================
        h_t_diff = h_t_diff if h_t_diff is not None else torch.zeros_like(h_t)
        h_a_diff = h_a_diff if h_a_diff is not None else torch.zeros_like(h_t)
        h_v_diff = h_v_diff if h_v_diff is not None else torch.zeros_like(h_t)

        h_t_enh = h_t_enh if h_t_enh is not None else torch.zeros_like(h_t)
        h_a_enh = h_a_enh if h_a_enh is not None else torch.zeros_like(h_t)
        h_v_enh = h_v_enh if h_v_enh is not None else torch.zeros_like(h_t)

        ta_decommon = ta_decommon if ta_decommon is not None else torch.zeros_like(h_t)
        tv_decommon = tv_decommon if tv_decommon is not None else torch.zeros_like(h_t)
        av_decommon = av_decommon if av_decommon is not None else torch.zeros_like(h_t)

        # =========================
        # 10) 用于最终预测的特征
        # 先沿用你现在的 text 主导设计
        # =========================
        t_diff_cls = h_t_diff[:, 0]
        t_enh_cls = h_t_enh[:, 0]
        t_mod_cls = (
            ta_decommon[:,0]
            +
            tv_decommon[:,0]
        )/2

        cross_feat = self.cross_attention_fusion(
            # Diff Query
            h_t_diff,h_a_diff,h_v_diff,
            # Original modality Key
            h_t,h_a,h_v,
            # Enhancement Value
            h_t_enh,h_a_enh,h_v_enh,
            # DeCommon Value
            ta_decommon,tv_decommon,av_decommon
        )

        # CLS作为最终融合表示
        fused_cross_feat = cross_feat[:,0]

        t_enh_cls = F.layer_norm(t_enh_cls, normalized_shape=(self.dim,))
        t_diff_cls = F.layer_norm(t_diff_cls, normalized_shape=(self.dim,))
        t_mod_cls = F.layer_norm(t_mod_cls, normalized_shape=(self.dim,))

        pred_result = self.pred_guider(
            fused_cross_feat=fused_cross_feat,
            enh_feat=t_enh_cls,
            diff_feat=t_diff_cls,
            mod_feat=t_mod_cls,
            label=label
        )

        # =========================
        # 11) 输出
        # =========================
        output = {
            'result': pred_result['final_pred'],
            'fused_weights': pred_result['final_weights']
        }

        if self.training and label is not None:
            task_loss = pred_result['total_loss']

            # 不再简单平均，改为显式加权
            mmi_total_loss = (
                self.intra_weight * intra_mmi_loss +
                self.inter_weight * inter_mmi_loss +
                self.decommon_weight * decommon_mmi_loss
            )

            total_loss = task_loss + self.mmi_weight * mmi_total_loss

            output['loss'] = total_loss
            output['task_loss'] = task_loss.detach()
            output['mmi_loss'] = mmi_total_loss.detach()

            output['intra_mmi_loss'] = intra_mmi_loss.detach()
            output['inter_mmi_loss'] = inter_mmi_loss.detach()
            output['decommon_mmi_loss'] = decommon_mmi_loss.detach()

        return output