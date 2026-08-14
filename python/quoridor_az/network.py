"""Quoridor AlphaZero policy + value network (Phase 2.3).

A vanilla AlphaZero-style dual-head residual network, optionally refined with
Lc0-style squeeze-excitation (SE) blocks:

    input (B, 7, 9, 9)
        -> ConvBlock stem            (3x3 conv -> BN -> ReLU, lifts 7 -> C planes)
        -> tower of `blocks` ResidualBlock(s) at constant width C    (spatial 9x9 preserved)
        -> PolicyHead  -> raw logits  (B, 209)
        -> ValueHead   -> tanh scalar (B, 1) in [-1, 1]

The network emits **raw, unmasked, pre-softmax** policy logits. Applying the
legal mask and the softmax is the job of the Phase 2.4 inference wrapper — never
do it here, or the MCTS priors and the policy cross-entropy loss break.

Tensor / action contract (mirrored in :mod:`quoridor_az.constants`, which is in
turn mirrored from the Rust ``encode.rs`` / ``action.rs``):

  * INPUT  : ``(B, N_PLANES=7, BOARD=9, BOARD=9)`` float32, CHW, canonical
             side-to-move frame.
  * POLICY : ``(B, N_ACTIONS=209)`` float32 raw logits. Column ``i`` == Rust
             action index ``i`` (0..81 pawn destination cells, 81..145 H-walls,
             145..209 V-walls).
  * VALUE  : ``(B, 1)`` float32 in ``[-1, 1]`` (tanh), side-to-move perspective.

The default configuration (``filters=64, blocks=8, se_enabled=True,
se_ratio=4, se_mode='scale_bias'``) has a verified parameter count of
**666027** on torch 2.10.0+cu128 (see ``tests/test_network.py``).
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import constants as C

__all__ = [
    "NetConfig",
    "ConvBlock",
    "SEBlock",
    "ResidualBlock",
    "PolicyHead",
    "ValueHead",
    "QuoridorNet",
    "build_network",
]

# Allowed squeeze-excitation excite variants.
_SE_MODES = ("scale_bias", "scale")


@dataclass(frozen=True)
class NetConfig:
    """Hyper-parameters describing a :class:`QuoridorNet` topology.

    Frozen so a config is a stable, hashable description of an architecture
    (handy for checkpoint metadata and experiment tracking). All shape-bearing
    fields default to the values that reproduce the golden 666027-param net.
    See the per-field docstrings in the Phase 2.3 spec for the rationale.
    """

    # --- Contract-bound dimensions (must mirror the Rust engine) ------------
    in_planes: int = C.N_PLANES        # 7  — stem Conv2d in_channels
    board_size: int = C.BOARD          # 9  — spatial H == W (feature maps stay 9x9)
    n_actions: int = C.N_ACTIONS       # 140 — policy Linear out_features

    # --- Trunk width / depth ------------------------------------------------
    filters: int = 128                 # channel width C of stem + every ResBlock
    blocks: int = 12                   # number of ResidualBlock modules (>= 0)

    # --- Global-pooling bias (KataGo) ----------------------------------------
    # Every `gpool_every`-th residual block adds a GLOBAL-POOLING BIAS to its
    # branch: (avg+max spatial pool -> Linear -> per-channel bias). Injects
    # global state (walls-left, race tempo) into conv layers that 3x3 kernels
    # propagate poorly. 0 disables.
    gpool_every: int = 3

    # --- Nested-bottleneck residual blocks (KataGo b-nbt) ---------------------
    # When True, residual blocks use 1x1 C->C/2, two 3x3 at C/2, 1x1 C/2->C:
    # more effective depth per parameter/FLOP than plain blocks.
    nbt: bool = False

    # --- Attention trunk (Lc0 BT-style) ---------------------------------------
    # `attn_blocks` pre-LN transformer encoder blocks appended AFTER the conv
    # tower, operating on the 81 board cells as tokens (flatten 9x9 -> 81 x C,
    # + learned absolute positional embedding, MHA + MLP, reshape back to
    # (B, C, 9, 9) for the unchanged conv heads). blocks=0 + attn_blocks=N is a
    # pure transformer trunk (the 3x3 stem doubles as the patch embed); both
    # towers together is the hybrid. Wall/path connectivity is long-range —
    # attention is the strong version of the global signal gpool injects.
    attn_blocks: int = 0
    attn_heads: int = 8
    attn_mlp_ratio: int = 4

    # --- Squeeze-excitation -------------------------------------------------
    se_enabled: bool = True            # insert an SEBlock on each residual branch
    se_ratio: int = 4                  # squeeze divisor: sq = max(1, filters // se_ratio)
    se_mode: str = "scale_bias"        # 'scale_bias' (Lc0) or 'scale' (vanilla SENet)

    # --- Head widths --------------------------------------------------------
    policy_channels: int = 8           # intermediate 1x1-conv width in the CONV policy head
    value_channels: int = 4            # 1x1 conv channels in the value head
    value_hidden: int = 256            # value-head MLP hidden width

    # --- Conv / BN knobs ----------------------------------------------------
    conv_bias: bool = False            # keep False: BN's beta absorbs any bias
    bn_eps: float = 1e-5               # BatchNorm2d epsilon (torch default)
    bn_momentum: float = 0.1           # BatchNorm2d momentum (torch default)

    def __post_init__(self) -> None:
        if self.se_mode not in _SE_MODES:
            raise ValueError(
                f"se_mode must be one of {_SE_MODES}, got {self.se_mode!r}"
            )
        if self.in_planes <= 0:
            raise ValueError(f"in_planes must be > 0, got {self.in_planes}")
        if self.board_size <= 0:
            raise ValueError(f"board_size must be > 0, got {self.board_size}")
        if self.n_actions <= 0:
            raise ValueError(f"n_actions must be > 0, got {self.n_actions}")
        if self.filters <= 0:
            raise ValueError(f"filters must be > 0, got {self.filters}")
        if self.blocks < 0:
            raise ValueError(f"blocks must be >= 0, got {self.blocks}")
        if self.se_ratio < 1:
            raise ValueError(f"se_ratio must be >= 1, got {self.se_ratio}")
        if self.attn_blocks < 0:
            raise ValueError(f"attn_blocks must be >= 0, got {self.attn_blocks}")
        if self.attn_blocks > 0 and self.filters % self.attn_heads != 0:
            raise ValueError(
                f"filters ({self.filters}) must be divisible by attn_heads "
                f"({self.attn_heads})"
            )
        if self.policy_channels <= 0:
            raise ValueError(
                f"policy_channels must be > 0, got {self.policy_channels}"
            )
        if self.value_channels <= 0:
            raise ValueError(
                f"value_channels must be > 0, got {self.value_channels}"
            )
        if self.value_hidden <= 0:
            raise ValueError(f"value_hidden must be > 0, got {self.value_hidden}")

    @property
    def plane_cells(self) -> int:
        """Flattened spatial size ``board_size ** 2`` (head Linear fan-in base).

        Always derived — never hardcode 81/162 — so a non-9 board still works.
        """
        return self.board_size * self.board_size


class ConvBlock(nn.Module):
    """Input stem: ``Conv3x3 -> BN -> ReLU``, lifting encoder planes to width C.

    Shapes: ``(B, in_planes, 9, 9) -> (B, filters, 9, 9)``.
    """

    def __init__(self, cfg: NetConfig) -> None:
        super().__init__()
        self.conv = nn.Conv2d(
            cfg.in_planes,
            cfg.filters,
            kernel_size=3,
            stride=1,
            padding=1,
            bias=cfg.conv_bias,
        )
        self.bn = nn.BatchNorm2d(
            cfg.filters, eps=cfg.bn_eps, momentum=cfg.bn_momentum
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.relu(self.bn(self.conv(x)))


class SEBlock(nn.Module):
    """Squeeze-and-excitation recalibration applied to a residual branch.

    Squeeze (global average pool over the 9x9 plane) -> reduce ``Linear(C->sq)
    + ReLU`` -> excite. Two excite variants:

      * ``scale_bias`` (Lc0, default): ``fc2`` -> ``2C``, split into per-channel
        scale and bias, ``out = sigmoid(scale) * u + bias``.
      * ``scale`` (vanilla SENet): ``fc2`` -> ``C``, ``out = sigmoid(g) * u``.

    ``sq = max(1, filters // se_ratio)`` (the ``max`` guards ``filters < se_ratio``,
    avoiding a zero-width Linear). Shapes are preserved: ``(B, C, 9, 9) ->
    (B, C, 9, 9)``.
    """

    def __init__(self, cfg: NetConfig) -> None:
        super().__init__()
        c = cfg.filters
        sq = max(1, c // cfg.se_ratio)
        self.mode = cfg.se_mode
        self.channels = c
        # Reduce ("squeeze") FC, then the excite FC whose width depends on mode.
        self.fc1 = nn.Linear(c, sq, bias=True)
        out_features = 2 * c if cfg.se_mode == "scale_bias" else c
        self.fc2 = nn.Linear(sq, out_features, bias=True)

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        b, c, _, _ = u.shape
        # (1) Squeeze: global average pool over the spatial plane -> (B, C).
        z = u.mean(dim=(2, 3))
        # (2) Reduce -> (B, sq).
        a = F.relu(self.fc1(z))
        # (3) Excite.
        o = self.fc2(a)
        if self.mode == "scale_bias":
            scale = o[:, : c].view(b, c, 1, 1)
            bias = o[:, c:].view(b, c, 1, 1)
            return torch.sigmoid(scale) * u + bias
        # mode == "scale"
        g = o.view(b, c, 1, 1)
        return torch.sigmoid(g) * u


class ResidualBlock(nn.Module):
    """Vanilla AZ residual unit at constant width C, optionally SE-gated.

    ``branch = Conv3x3 -> BN -> ReLU -> Conv3x3 -> BN``; if SE is enabled the
    branch is recalibrated by an :class:`SEBlock` *after* ``conv2+bn2`` and
    *before* the skip-add; finally ``out = ReLU(branch + identity)`` where
    ``identity`` is the block input. The post-add ReLU is a fresh, non-inplace
    op so it never clobbers the identity tensor.

    Shapes: ``(B, filters, 9, 9) -> (B, filters, 9, 9)``.
    """

    def __init__(self, cfg: NetConfig, use_gpool: bool = False) -> None:
        super().__init__()
        c = cfg.filters
        self.conv1 = nn.Conv2d(
            c, c, kernel_size=3, stride=1, padding=1, bias=cfg.conv_bias
        )
        self.bn1 = nn.BatchNorm2d(c, eps=cfg.bn_eps, momentum=cfg.bn_momentum)
        self.conv2 = nn.Conv2d(
            c, c, kernel_size=3, stride=1, padding=1, bias=cfg.conv_bias
        )
        self.bn2 = nn.BatchNorm2d(c, eps=cfg.bn_eps, momentum=cfg.bn_momentum)
        # SEBlock is constructed ONLY when enabled, so a disabled SE leaves no
        # dead parameters behind.
        self.se = SEBlock(cfg) if cfg.se_enabled else None
        # Global-pooling bias on designated blocks (see NetConfig.gpool_every).
        self.gpool = GPoolBias(c) if use_gpool else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        if self.se is not None:
            out = self.se(out)
        if self.gpool is not None:
            out = self.gpool(out)
        # Fresh non-inplace ReLU on (branch + identity); never aliases identity.
        return F.relu(out + identity)


class GPoolBias(nn.Module):
    """KataGo-style global-pooling bias: ``concat(avgpool, maxpool) (B,2C) ->
    Linear(2C->C) -> +bias[:, :, None, None]``. Gives every spatial location
    direct access to global aggregates (wall inventories, overall race state)
    that stacked 3x3 convs propagate slowly. Zero-init Linear = identity at
    init (safe residual start)."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.fc = nn.Linear(2 * channels, channels, bias=True)
        nn.init.zeros_(self.fc.weight)
        nn.init.zeros_(self.fc.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg = x.mean(dim=(2, 3))
        mx = x.amax(dim=(2, 3))
        bias = self.fc(torch.cat([avg, mx], dim=1))
        return x + bias[:, :, None, None]


class NestedBottleneckBlock(nn.Module):
    """KataGo-style nested-bottleneck residual block: ``1x1 C->C/2 -> BN ->
    ReLU -> 3x3 -> BN -> ReLU -> 3x3 -> BN -> ReLU -> 1x1 C/2->C -> BN`` (+SE,
    +optional gpool) then the skip-add. More depth per parameter than the plain
    block."""

    def __init__(self, cfg: NetConfig, use_gpool: bool) -> None:
        super().__init__()
        c = cfg.filters
        h = max(1, c // 2)
        self.reduce = nn.Conv2d(c, h, kernel_size=1, bias=cfg.conv_bias)
        self.bn_r = nn.BatchNorm2d(h, eps=cfg.bn_eps, momentum=cfg.bn_momentum)
        self.conv1 = nn.Conv2d(h, h, kernel_size=3, padding=1, bias=cfg.conv_bias)
        self.bn1 = nn.BatchNorm2d(h, eps=cfg.bn_eps, momentum=cfg.bn_momentum)
        self.conv2 = nn.Conv2d(h, h, kernel_size=3, padding=1, bias=cfg.conv_bias)
        self.bn2 = nn.BatchNorm2d(h, eps=cfg.bn_eps, momentum=cfg.bn_momentum)
        self.expand = nn.Conv2d(h, c, kernel_size=1, bias=cfg.conv_bias)
        self.bn_e = nn.BatchNorm2d(c, eps=cfg.bn_eps, momentum=cfg.bn_momentum)
        self.se = SEBlock(cfg) if cfg.se_enabled else None
        self.gpool = GPoolBias(c) if use_gpool else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x
        out = F.relu(self.bn_r(self.reduce(x)))
        out = F.relu(self.bn1(self.conv1(out)))
        out = F.relu(self.bn2(self.conv2(out)))
        out = self.bn_e(self.expand(out))
        if self.se is not None:
            out = self.se(out)
        if self.gpool is not None:
            out = self.gpool(out)
        return F.relu(out + identity)


class AttentionBlock(nn.Module):
    """Pre-LN transformer encoder block over the 81 board-cell tokens.

    ``x = x + MHA(LN(x)); x = x + MLP(LN(x))`` on ``(B, 81, C)``. Identity-start
    (zero-init MHA out_proj and MLP output Linear) matches the conv tower's
    zero-gamma convention so a fresh hybrid stacks as an exact identity.
    Traceable: nn.MultiheadAttention(batch_first=True) + LayerNorm only.
    """

    def __init__(self, cfg: NetConfig) -> None:
        super().__init__()
        c = cfg.filters
        self.n_heads = cfg.attn_heads
        self.head_dim = c // cfg.attn_heads
        self.scale = self.head_dim ** -0.5
        self.ln1 = nn.LayerNorm(c)
        # Explicit QKV attention (NOT nn.MultiheadAttention: its fast-path
        # dispatch flips between trace invocations and fails the trace sanity
        # check; plain matmuls are deterministic and TRT-friendly at 81 tokens).
        self.qkv = nn.Linear(c, 3 * c)
        self.proj = nn.Linear(c, c)
        self.ln2 = nn.LayerNorm(c)
        h = c * cfg.attn_mlp_ratio
        self.mlp_fc1 = nn.Linear(c, h)
        self.mlp_fc2 = nn.Linear(h, c)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, n, c = x.shape
        a = self.ln1(x)
        qkv = self.qkv(a).reshape(b, n, 3, self.n_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)               # (3, B, H, 81, hd)
        q, k, v = qkv[0], qkv[1], qkv[2]
        att = torch.softmax((q @ k.transpose(-2, -1)) * self.scale, dim=-1)
        a = (att @ v).transpose(1, 2).reshape(b, n, c)  # (B, 81, C)
        x = x + self.proj(a)
        m = self.ln2(x)
        m = self.mlp_fc2(F.gelu(self.mlp_fc1(m)))
        return x + m


class AuxHead(nn.Module):
    """Auxiliary regression head: ``Conv1x1(filters->2) -> BN -> ReLU ->
    flatten -> Linear(162->2)``; output ``(B, 2)`` = [moves-left in [0,1] via
    sigmoid, final race differential in [-1,1] via tanh]. Pure training-signal
    amplifier — ignored at play time."""

    def __init__(self, cfg: NetConfig) -> None:
        super().__init__()
        self.conv = nn.Conv2d(cfg.filters, 2, kernel_size=1, bias=False)
        self.bn = nn.BatchNorm2d(2, eps=cfg.bn_eps, momentum=cfg.bn_momentum)
        self.fc = nn.Linear(2 * cfg.plane_cells, 2, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.bn(self.conv(x)))
        x = self.fc(x.flatten(1))
        return torch.cat(
            [torch.sigmoid(x[:, :1]), torch.tanh(x[:, 1:])], dim=1
        )


class PolicyHead(nn.Module):
    """CONVOLUTIONAL policy head emitting RAW logits over the SPATIAL
    209-action space (81 pawn destination cells + 64 H + 64 V wall slots).

    ``Conv1x1(filters->policy_channels) -> BN -> ReLU ->
    Conv1x1(policy_channels->3, bias) -> slice/flatten -> concat``:

    * channel 0, full 9x9   -> the 81 pawn-destination logits (row-major), and
    * channels 1/2, [:8,:8] -> the 64 horizontal / 64 vertical wall-slot logits
      (slot ``s = sr*8 + sc`` reads cell ``(sr, sc)`` — exactly where
      ``encode.rs`` writes wall occupancy/legality),

    so every logit is produced AT the board location it refers to: policy
    gradients flow to spatial coordinates instead of through a flat FC. The
    output stays unmasked, pre-softmax raw logits (no softmax / mask here) and
    column ``i`` remains Rust action index ``i``.

    Shapes: ``(B, filters, 9, 9) -> (B, n_actions=209)``.
    """

    def __init__(self, cfg: NetConfig) -> None:
        super().__init__()
        self.conv = nn.Conv2d(
            cfg.filters, cfg.policy_channels, kernel_size=1, stride=1,
            padding=0, bias=False,
        )
        self.bn = nn.BatchNorm2d(
            cfg.policy_channels, eps=cfg.bn_eps, momentum=cfg.bn_momentum
        )
        self.out = nn.Conv2d(
            cfg.policy_channels, 3, kernel_size=1, stride=1, padding=0, bias=True
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.bn(self.conv(x)))
        x = self.out(x)  # (B, 3, 9, 9) raw spatial logits
        pawn = x[:, 0].flatten(1)                    # (B, 81)
        hw = x[:, 1, :8, :8].flatten(1)              # (B, 64)
        vw = x[:, 2, :8, :8].flatten(1)              # (B, 64)
        return torch.cat([pawn, hw, vw], dim=1)      # (B, 209) raw logits


class ValueHead(nn.Module):
    """Value head producing a tanh-bounded scalar in ``[-1, 1]``.

    ``Conv1x1(filters->value_channels) -> BN -> ReLU -> flatten ->
    Linear(value_channels*board_size**2 -> value_hidden) -> ReLU ->
    Linear(value_hidden -> 1) -> tanh``.

    ``tanh`` is the LAST op (mandatory; it is the only thing guaranteeing the
    ``[-1, 1]`` contract). The trailing dim is kept — output is ``(B, 1)``, never
    squeezed to ``(B,)`` — so MSE-vs-target broadcasting stays correct.

    Shapes: ``(B, filters, 9, 9) -> (B, 1)``.
    """

    def __init__(self, cfg: NetConfig) -> None:
        super().__init__()
        self.conv = nn.Conv2d(
            cfg.filters, cfg.value_channels, kernel_size=1, stride=1,
            padding=0, bias=False,
        )
        self.bn = nn.BatchNorm2d(
            cfg.value_channels, eps=cfg.bn_eps, momentum=cfg.bn_momentum
        )
        self.fc1 = nn.Linear(
            cfg.value_channels * cfg.plane_cells, cfg.value_hidden, bias=True
        )
        self.fc2 = nn.Linear(cfg.value_hidden, 1, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.bn(self.conv(x)))
        x = x.flatten(1)
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        return torch.tanh(x)  # last op; guarantees [-1, 1], keeps shape (B, 1)


class QuoridorNet(nn.Module):
    """Dual-head (policy + value) residual network for Quoridor AlphaZero.

    Built from a :class:`NetConfig`. Holds a :class:`ConvBlock` stem, an
    ``nn.ModuleList`` tower of ``blocks`` :class:`ResidualBlock`(s), a
    :class:`PolicyHead`, and a :class:`ValueHead`. ``forward(x)`` returns the
    fixed 2-tuple ``(policy_logits, value)``.

    A fixed AZ-style weight init is applied at construction (see
    :meth:`_init_weights`): Kaiming-normal convs, BN identity-start (each
    ResBlock ``bn2`` gamma = 0), zero Linear biases, a zero-init final value
    Linear (neutral ~0 eval at init), and zero-init SE excite (``fc2``) weights
    so each block starts as an exact identity. ``forward`` performs NO device or
    dtype casts.
    """

    def __init__(self, config: NetConfig | None = None) -> None:
        super().__init__()
        self.config = config if config is not None else NetConfig()
        cfg = self.config

        self.stem = ConvBlock(cfg)
        def gp(i: int) -> bool:
            return cfg.gpool_every > 0 and (i % cfg.gpool_every) == cfg.gpool_every - 1

        if cfg.nbt:
            self.tower = nn.ModuleList(
                NestedBottleneckBlock(cfg, gp(i)) for i in range(cfg.blocks)
            )
        else:
            self.tower = nn.ModuleList(
                ResidualBlock(cfg, gp(i)) for i in range(cfg.blocks)
            )
        # Attention tower (Lc0 BT-style) after the conv tower; the learned
        # absolute positional embedding is appropriate here — the board is a
        # fixed 81-cell geometry, added ONCE at the conv->token transition.
        if cfg.attn_blocks > 0:
            self.pos_emb = nn.Parameter(
                torch.zeros(1, cfg.plane_cells, cfg.filters)
            )
            self.attn_tower = nn.ModuleList(
                AttentionBlock(cfg) for _ in range(cfg.attn_blocks)
            )
            # heads count is not recoverable from parameter shapes (in_proj is
            # 3C x C regardless) — persist it so config_from_state_dict works.
            self.register_buffer(
                "attn_meta",
                torch.tensor([cfg.attn_heads, cfg.attn_mlp_ratio]),
            )
        else:
            self.pos_emb = None
            self.attn_tower = None
        self.policy_head = PolicyHead(cfg)
        self.value_head = ValueHead(cfg)
        self.aux_head = AuxHead(cfg)

        self._init_weights()

    # -- construction-time weight init --------------------------------------
    def _init_weights(self) -> None:
        """Apply the fixed AZ/Lc0 weight initialization.

        Generic pass over all submodules, then a few targeted overrides that
        make a freshly built net start as a near-identity with a neutral value
        output (|value| ~= 0). Matters for Phase-4 training stability; the
        Phase-2.3 shape gate passes with any init.
        """
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                # Kaiming-normal tuned for the ReLU that follows each conv.
                nn.init.kaiming_normal_(
                    m.weight, mode="fan_out", nonlinearity="relu"
                )
                if m.bias is not None:  # convs feeding BN use bias=False
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)   # gamma
                nn.init.zeros_(m.bias)    # beta
            elif isinstance(m, nn.Linear):
                nn.init.zeros_(m.bias)

        # Residual identity-start: zero each ResBlock's second BN gamma so the
        # branch contributes nothing at init (out = ReLU(0 + identity)).
        for block in self.tower:
            # Identity-start: zero the branch's LAST BN gamma (bn2 on plain
            # blocks, bn_e on nested-bottleneck blocks).
            last_bn = getattr(block, "bn_e", None) or block.bn2
            nn.init.zeros_(last_bn.weight)
            # Clean SE identity-start: zero the excite FC so the gate output is
            # a constant (sigmoid(0)=0.5 scale, 0 bias) on an already-zero branch.
            if block.se is not None:
                nn.init.zeros_(block.se.fc2.weight)
                nn.init.zeros_(block.se.fc2.bias)

        # Attention identity-start: zero MHA out_proj + MLP output so each
        # block contributes nothing at init (mirrors the conv zero-gamma start).
        if self.attn_tower is not None:
            for blk in self.attn_tower:
                nn.init.zeros_(blk.proj.weight)
                nn.init.zeros_(blk.proj.bias)
                nn.init.zeros_(blk.mlp_fc2.weight)
                nn.init.zeros_(blk.mlp_fc2.bias)

        # Neutral value at init: zero the final value Linear weight so the net
        # outputs value ~= tanh(0) = 0 for any input (friendly to early MCTS).
        nn.init.zeros_(self.value_head.fc2.weight)

    # -- forward ------------------------------------------------------------
    def forward(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run stem -> tower -> (policy, value, aux) on a CHW batch.

        Args:
            x: ``(B, in_planes, board_size, board_size)`` float32 on any device.

        Returns:
            ``(policy_logits, value)`` where ``policy_logits`` is ``(B, n_actions)``
            raw logits and ``value`` is ``(B, 1)`` in ``[-1, 1]``. Both live on
            ``x.device`` with ``x.dtype`` — forward contains no device/dtype casts.
        """
        # Fail loud on NHWC or a wrong plane count before any conv runs. Use
        # explicit raises (not `assert`) so the guards survive `python -O` /
        # PYTHONOPTIMIZE, where asserts are stripped and a bad layout would
        # otherwise hit the stem conv with a cryptic channel-count error.
        if x.dim() != 4:
            raise ValueError(f"expected 4D (B,C,H,W) input, got {x.dim()}D")
        if x.shape[1] != self.config.in_planes:
            raise ValueError(
                f"expected {self.config.in_planes} input planes, got {x.shape[1]} "
                f"(is the tensor NHWC instead of CHW?)"
            )

        x = self.stem(x)
        for block in self.tower:
            x = block(x)
        if self.attn_tower is not None:
            b, c, h, w = x.shape
            t = x.flatten(2).transpose(1, 2)          # (B, 81, C)
            t = t + self.pos_emb
            for blk in self.attn_tower:
                t = blk(t)
            x = t.transpose(1, 2).reshape(b, c, h, w)  # back to (B, C, 9, 9)
        policy_logits = self.policy_head(x)
        value = self.value_head(x)
        aux = self.aux_head(x)
        return policy_logits, value, aux

    # -- convenience --------------------------------------------------------
    def num_parameters(self, trainable_only: bool = False) -> int:
        """Total number of parameters (optionally only trainable ones)."""
        return sum(
            p.numel()
            for p in self.parameters()
            if (p.requires_grad or not trainable_only)
        )


def config_from_env() -> NetConfig:
    """NetConfig from QUORIDOR_* env vars (unset = golden 64x8 defaults).

    Knobs: QUORIDOR_FILTERS, QUORIDOR_BLOCKS, QUORIDOR_POLICY_CHANNELS,
    QUORIDOR_VALUE_HIDDEN. Used by the trace script so one env line scales the
    architecture without touching the golden default (which parity tests pin).
    """
    import os
    d = NetConfig()
    return NetConfig(
        filters=int(os.environ.get("QUORIDOR_FILTERS", d.filters)),
        blocks=int(os.environ.get("QUORIDOR_BLOCKS", d.blocks)),
        policy_channels=int(os.environ.get("QUORIDOR_POLICY_CHANNELS", d.policy_channels)),
        value_hidden=int(os.environ.get("QUORIDOR_VALUE_HIDDEN", d.value_hidden)),
        gpool_every=int(os.environ.get("QUORIDOR_GPOOL_EVERY", d.gpool_every)),
        nbt=os.environ.get("QUORIDOR_NBT", "1" if d.nbt else "0") == "1",
        attn_blocks=int(os.environ.get("QUORIDOR_ATTN_BLOCKS", d.attn_blocks)),
        attn_heads=int(os.environ.get("QUORIDOR_ATTN_HEADS", d.attn_heads)),
        attn_mlp_ratio=int(os.environ.get("QUORIDOR_ATTN_MLP_RATIO", d.attn_mlp_ratio)),
        in_planes=int(os.environ.get("QUORIDOR_PLANES", d.in_planes)),
    )


def config_from_state_dict(sd) -> NetConfig:
    """Infer the NetConfig of a checkpoint from its state_dict shapes.

    Lets loaders (sm121 exporter, analysis tools) rebuild the right eager net
    for ANY checkpoint arch instead of assuming the golden one: filters from the
    stem conv [F,7,3,3], blocks by counting tower.N.conv1 keys, policy/value
    head widths from their conv/fc shapes.
    """
    filters = sd["stem.conv.weight"].shape[0]
    in_planes = sd["stem.conv.weight"].shape[1]  # 16 classic / 20 v20 wall-saliency
    blocks = len({k.split(".")[1] for k in sd if k.startswith("tower.")})
    policy_channels = sd["policy_head.conv.weight"].shape[0]
    value_channels = sd["value_head.conv.weight"].shape[0]
    value_hidden = sd["value_head.fc1.weight"].shape[0]
    nbt = any(k.startswith("tower.0.reduce") for k in sd)
    gpool_blocks = sorted(
        {int(k.split(".")[1]) for k in sd if ".gpool." in k and k.startswith("tower.")}
    )
    gpool_every = (gpool_blocks[0] + 1) if gpool_blocks else 0
    attn_blocks = len(
        {k.split(".")[1] for k in sd if k.startswith("attn_tower.")}
    )
    if attn_blocks and "attn_meta" in sd:
        attn_heads, attn_mlp_ratio = (int(v) for v in sd["attn_meta"])
    else:
        attn_heads, attn_mlp_ratio = 8, 4
    return NetConfig(
        filters=int(filters), blocks=int(blocks),
        policy_channels=int(policy_channels), value_channels=int(value_channels),
        value_hidden=int(value_hidden), gpool_every=int(gpool_every), nbt=nbt,
        attn_blocks=attn_blocks, attn_heads=attn_heads,
        attn_mlp_ratio=attn_mlp_ratio, in_planes=int(in_planes),
    )


def build_network(config: NetConfig | None = None) -> QuoridorNet:
    """Construct a :class:`QuoridorNet` from ``config`` (or the default config).

    Thin factory kept as a stable entry point for Phase 2.4/4 (inference
    wrapper, training loop) so callers need not import the class directly.
    """
    return QuoridorNet(config if config is not None else NetConfig())
