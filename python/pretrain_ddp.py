"""2-node data-parallel supervised pretrain over the ConnectX-linked DGX Sparks.

Python/DDP port of src/bin/pretrain.rs (recipe parity, see below). Run under
torchrun, one rank per Spark:

  # rank 0 (Spark1, master; iface = the ConnectX port):
  NCCL_SOCKET_IFNAME=enp1s0f1np1 GLOO_SOCKET_IFNAME=enp1s0f1np1 \
  torchrun --nnodes=2 --nproc-per-node=1 --node-rank=0 \
      --master-addr=<MASTER-ADDR> --master-port=29500 \
      python/pretrain_ddp.py
  # rank 1 (Spark2): same, --node-rank=1

Env knobs (mirroring pretrain.rs):
  QUORIDOR_CORPUS   shard-dir root            (default runs/corpus_v2)
  QUORIDOR_OUT      traced .pt out            (default runs/pretrain/pretrained_ddp.pt)
  QUORIDOR_STEPS    GLOBAL optimizer steps    (default 22000 == 44k@batch256 samples)
  QUORIDOR_BATCH    per-rank batch            (default 256; global = batch * world)
  QUORIDOR_LR       peak lr                   (default 6e-4)
  QUORIDOR_EMA      ema decay                 (default 0.999)
  QUORIDOR_AUX_W    aux-head loss weight      (default 0.1)
  QUORIDOR_SAVE_EVERY checkpoint cadence      (default 2000)
  QUORIDOR_SEED     rng seed                  (default 0x9E7A)
  QUORIDOR_FILTERS / QUORIDOR_BLOCKS          arch (via network.config_from_env)

Recipe parity vs pretrain.rs: AdamW(coupled decoupled wd 1e-4), grad-clip 5.0,
cosine(warmup 300, min_lr 1e-5), soft-CE over all 209 actions (unmasked), value
MSE on (B,1), aux MSE x 0.1, mirror augmentation p=0.5 per draw, uniform-with-
replacement sampling, EMA shadow exported at every checkpoint.
KNOWN DIVERGENCE: the Rust trainer fine-tunes a traced module with BatchNorm
eval-baked (running stats frozen at init); here the eager net trains with LIVE
BatchNorm and exports eval-mode running stats — the standard (better) behavior.

Mirror parity is verifiable against the Rust ground truth:
  ./target/release/dump_mirror runs/corpus_v2   # writes mirror_pairs.bin
  python3 python/pretrain_ddp.py --verify-mirror runs/pretrain/mirror_pairs.bin
"""

from __future__ import annotations

import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from quoridor_az.network import build_network, config_from_env  # noqa: E402

PLANES, H, W = int(os.environ.get("QUORIDOR_PLANES", "16")), 9, 9  # 20 = v20 wall-saliency encoding
TENSOR_LEN = PLANES * H * W
N_ACTIONS = 209
# encode.rs mirror_state_into plane classes (verified against dump_mirror):
FLIP9 = [0, 1, 7, 8, 9, 10, 14, 15]  # full 9-column flip (c -> 8-c)
FLIP8 = [2, 3, 11, 12]               # wall planes: c -> 7-c for c<8, col 8 kept
# every other plane is a scalar broadcast, copied verbatim.
if PLANES == 20:
    # v20 wall-saliency planes 16-19 live on the 8x8 slot grid like the wall
    # occupancy planes -> same 8-column flip. Orientation does not swap under
    # a left-right mirror (H stays H, V stays V).
    FLIP8 = FLIP8 + [16, 17, 18, 19]


def env_s(k: str, d: str) -> str:
    return os.environ.get(k) or d


def env_i(k: str, d: int) -> int:
    try:
        return int(os.environ.get(k, ""))
    except ValueError:
        return d


def env_f(k: str, d: float) -> float:
    try:
        return float(os.environ.get(k, ""))
    except ValueError:
        return d


# ---------------------------------------------------------------- mirror ---- #

def mirror_perm() -> np.ndarray:
    """action.rs mirror_action as a 209-permutation: out[mirror(a)] = in[a],
    self-inverse, so gathering with the perm applies the mirror."""
    p = np.zeros(N_ACTIONS, dtype=np.int64)
    for a in range(81):
        r, c = divmod(a, 9)
        p[a] = r * 9 + (8 - c)
    for s in range(64):
        p[81 + s] = 81 + (s ^ 7)
        p[145 + s] = 145 + (s ^ 7)
    return p


MIRROR_PERM = torch.from_numpy(mirror_perm())


def mirror_states(x: torch.Tensor) -> torch.Tensor:
    """Plane-aware column flip of a (B,16,9,9) batch (encode.rs semantics)."""
    out = x.clone()
    out[:, FLIP9] = torch.flip(x[:, FLIP9], dims=[-1])
    out[:, FLIP8, :, :8] = torch.flip(x[:, FLIP8, :, :8], dims=[-1])
    return out


def verify_mirror(dump_path: str) -> None:
    raw = np.fromfile(dump_path, dtype="<f4")
    per = TENSOR_LEN + TENSOR_LEN + N_ACTIONS + N_ACTIONS
    n = raw.size // per
    assert n * per == raw.size, f"bad dump size {raw.size}"
    o = 0
    states = raw[o : o + n * TENSOR_LEN].reshape(n, PLANES, H, W); o += n * TENSOR_LEN
    mstates = raw[o : o + n * TENSOR_LEN].reshape(n, PLANES, H, W); o += n * TENSOR_LEN
    pols = raw[o : o + n * N_ACTIONS].reshape(n, N_ACTIONS); o += n * N_ACTIONS
    mpols = raw[o : o + n * N_ACTIONS].reshape(n, N_ACTIONS)

    ms = mirror_states(torch.from_numpy(states.copy())).numpy()
    bad_planes = [
        p for p in range(PLANES) if not np.array_equal(ms[:, p], mstates[:, p])
    ]
    mp = torch.from_numpy(pols.copy())[:, MIRROR_PERM].numpy()
    pol_ok = np.array_equal(mp, mpols)
    invol = np.array_equal(
        mirror_states(mirror_states(torch.from_numpy(states.copy()))).numpy(), states
    )
    print(f"mirror parity on {n} rust ground-truth pairs:")
    print(f"  state planes mismatched: {bad_planes or 'NONE'}")
    print(f"  policy perm exact: {pol_ok}")
    print(f"  involution: {invol}")
    if bad_planes or not pol_ok or not invol:
        sys.exit(1)
    print("MIRROR PARITY OK")


# ------------------------------------------------------------------ data ---- #

def load_corpus(root: str, rank: int):
    dirs = sorted(
        d for d in Path(root).iterdir() if (d / "selfplay_states.bin").exists()
    )
    assert dirs, f"no shards under {root}"
    st, po, va, au = [], [], [], []
    for d in dirs:
        s = np.fromfile(d / "selfplay_states.bin", dtype="<f4")
        if s.size == 0 or s.size % TENSOR_LEN:
            continue
        k = s.size // TENSOR_LEN
        p = np.fromfile(d / "selfplay_policies.bin", dtype="<f4")
        v = np.fromfile(d / "selfplay_values.bin", dtype="<f4")
        a = np.fromfile(d / "selfplay_aux.bin", dtype="<f4")
        if p.size != k * N_ACTIONS or v.size != k or a.size != k * 2:
            continue
        st.append(s.reshape(k, TENSOR_LEN))
        po.append(p.reshape(k, N_ACTIONS))
        va.append(v)
        au.append(a.reshape(k, 2))
    states = np.concatenate(st)
    pols = np.concatenate(po)
    vals = np.concatenate(va)
    aux = np.concatenate(au)
    if rank == 0:
        print(f"corpus: {len(dirs)} shards -> {len(vals)} samples", flush=True)
    return states, pols, vals, aux


# ----------------------------------------------------------------- train ---- #

def lr_lambda_factory(total: int, warmup: int, peak: float, min_lr: float):
    def f(step: int) -> float:
        if step < warmup:
            return step / max(warmup, 1)
        span = max(total - warmup, 1)
        t = min(step - warmup, span) / span
        cos = 0.5 * (1.0 + math.cos(math.pi * t))
        return (min_lr + (peak - min_lr) * cos) / peak

    return f


def main() -> None:
    if len(sys.argv) >= 3 and sys.argv[1] == "--verify-mirror":
        verify_mirror(sys.argv[2])
        return

    import torch.distributed as dist
    from torch.nn.parallel import DistributedDataParallel as DDP

    rank = env_i("RANK", 0)
    world = env_i("WORLD_SIZE", 1)
    dist.init_process_group("nccl") if world > 1 else None
    dev = torch.device("cuda:0")
    torch.cuda.set_device(dev)

    corpus = env_s("QUORIDOR_CORPUS", "runs/corpus_v2")
    out = env_s("QUORIDOR_OUT", "runs/pretrain/pretrained_ddp.pt")
    steps = env_i("QUORIDOR_STEPS", 22_000)
    batch = env_i("QUORIDOR_BATCH", 256)
    peak_lr = env_f("QUORIDOR_LR", 6e-4)
    ema_d = env_f("QUORIDOR_EMA", 0.999)
    aux_w = env_f("QUORIDOR_AUX_W", 0.1)
    save_every = env_i("QUORIDOR_SAVE_EVERY", 2000)
    seed = env_i("QUORIDOR_SEED", 0x9E7A)

    cfg = config_from_env()
    net = build_network(cfg).to(dev)
    # QUORIDOR_INIT: warm-start from a prior checkpoint of the SAME arch (a
    # traced .pt from save_ckpt or the Rust trainer) — used by the distill run
    # to start from the sweep's 12k-step pretrain instead of random init.
    init_path = os.environ.get("QUORIDOR_INIT", "")
    if init_path:
        jit_init = torch.jit.load(init_path, map_location="cpu")
        net.load_state_dict(jit_init.state_dict())
        if rank == 0:
            print(f"warm init from {init_path}", flush=True)
    n_params = sum(p.numel() for p in net.parameters())
    if rank == 0:
        print(
            f"arch {cfg.blocks}x{cfg.filters} = {n_params} params | world {world} "
            f"global-batch {batch * world} steps {steps}",
            flush=True,
        )
    model = DDP(net, device_ids=[0]) if world > 1 else net

    # DISTILLATION: QUORIDOR_DISTILL_CACHE points at a distill_relabel.py npz
    # (states + TEACHER soft policy/value + original aux) — training then IS
    # distillation with zero further changes.
    cache = os.environ.get("QUORIDOR_DISTILL_CACHE", "")
    if cache:
        z = np.load(cache)
        states, pols, vals, aux = z["states"], z["pols"], z["vals"], z["aux"]
        if rank == 0:
            print(f"distill cache: {len(vals)} samples (teacher {z['teacher']})", flush=True)
    else:
        states, pols, vals, aux = load_corpus(corpus, rank)
    n_samples = len(vals)
    states_t = torch.from_numpy(states)  # CPU pinned-ish; gathered per batch
    pols_t = torch.from_numpy(pols)
    vals_t = torch.from_numpy(vals)
    aux_t = torch.from_numpy(aux)
    perm_dev = MIRROR_PERM.to(dev)

    opt = torch.optim.AdamW(net.parameters(), lr=peak_lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lr_lambda_factory(steps, 300, peak_lr, 1e-5)
    )
    gen = torch.Generator().manual_seed(seed + 7919 * rank)

    # EMA shadow (rank0 only; exported at every checkpoint like Trainer::save_model).
    ema = {k: v.detach().clone() for k, v in net.state_dict().items()} if rank == 0 else None

    def save_ckpt():
        if rank != 0:
            return
        # export EMA weights through an eval-mode trace (BN running stats live in
        # the state_dict, so EMA covers them too).
        exp = build_network(cfg).to(dev)
        exp.load_state_dict(ema)
        exp.eval()
        example = torch.zeros(1, cfg.in_planes, H, W, device=dev)
        with torch.no_grad():
            traced = torch.jit.trace(exp, example)
        tmp = out + ".tmp"
        traced.save(tmp)
        os.replace(tmp, out)

    wb = None
    if rank == 0 and os.environ.get("QUORIDOR_WANDB", "0") not in ("0", ""):
        import wandb  # only imported when tracking is enabled

        default_name = f"pretrain-{cfg.blocks}x{cfg.filters}-{os.path.basename(corpus.rstrip('/'))}"
        wb = wandb.init(
            project=os.environ.get("WANDB_PROJECT", "quoridor-az"),
            # QUORIDOR_WANDB_NAME distinguishes same-shape variants (gpool/nbt)
            # in arch sweeps; the config below carries the full topology.
            name=os.environ.get("QUORIDOR_WANDB_NAME") or default_name,
            config={
                "blocks": cfg.blocks, "filters": cfg.filters, "params": n_params,
                "gpool_every": cfg.gpool_every, "nbt": cfg.nbt,
                "se_enabled": cfg.se_enabled,
                "attn_blocks": cfg.attn_blocks, "attn_heads": cfg.attn_heads,
                "attn_mlp_ratio": cfg.attn_mlp_ratio,
                "world": world, "batch": batch, "global_batch": batch * world,
                "steps": steps, "peak_lr": peak_lr, "ema": ema_d, "aux_w": aux_w,
                "corpus": corpus, "samples": n_samples, "seed": seed,
            },
        )

    Path(out).parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    run_tot = run_kl = run_mse = 0.0
    wb_tot = wb_kl = wb_mse = 0.0
    model.train()
    for step in range(1, steps + 1):
        idx = torch.randint(0, n_samples, (batch,), generator=gen)
        x = states_t[idx].reshape(batch, PLANES, H, W).to(dev, non_blocking=True)
        tp = pols_t[idx].to(dev, non_blocking=True)
        tv = vals_t[idx].to(dev, non_blocking=True).reshape(batch, 1)
        ta = aux_t[idx].to(dev, non_blocking=True)
        # mirror p=0.5 per draw (plane-aware flip + action permutation).
        mask = torch.rand(batch, generator=gen).to(dev) < 0.5
        if mask.any():
            x[mask] = mirror_states(x[mask])
            tp[mask] = tp[mask][:, perm_dev]

        logits, value, aux_pred = model(x)
        logp = torch.log_softmax(logits, dim=-1)
        ce = -(tp * logp).sum(-1).mean()
        vmse = torch.nn.functional.mse_loss(value.reshape(batch, 1), tv)
        amse = torch.nn.functional.mse_loss(aux_pred.reshape(batch, 2), ta)
        total = ce + vmse + aux_w * amse

        opt.zero_grad(set_to_none=True)
        total.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
        opt.step()
        sched.step()
        if rank == 0:
            with torch.no_grad():
                sd = net.state_dict()
                for k, v in ema.items():
                    if v.dtype.is_floating_point:
                        v.mul_(ema_d).add_(sd[k].detach(), alpha=1.0 - ema_d)
                    else:
                        v.copy_(sd[k])
            ent = -(tp.clamp_min(1e-12) * tp.clamp_min(1e-12).log()).sum(-1).mean()
            run_tot += total.item()
            run_kl += (ce - ent).item()
            run_mse += vmse.item()
            wb_tot += total.item()
            wb_kl += (ce - ent).item()
            wb_mse += vmse.item()
            if wb and step % 100 == 0:
                wb.log(
                    {
                        "loss": wb_tot / 100, "policy_kl": wb_kl / 100,
                        "value_mse": wb_mse / 100, "lr": sched.get_last_lr()[0],
                        "minutes": (time.time() - t0) / 60,
                    },
                    step=step,
                )
                wb_tot = wb_kl = wb_mse = 0.0

        if step % save_every == 0:
            save_ckpt()
            if rank == 0:
                k = save_every
                print(
                    f"step {step}/{steps}  loss {run_tot / k:.4f} "
                    f"(kl {run_kl / k:.4f} mse {run_mse / k:.4f})  "
                    f"lr {sched.get_last_lr()[0]:.2e}  "
                    f"{(time.time() - t0) / 60:.1f} min elapsed  -> {out}",
                    flush=True,
                )
                run_tot = run_kl = run_mse = 0.0

    save_ckpt()
    if wb:
        wb.finish()
    if rank == 0:
        print(f"pretrain complete: {out}", flush=True)
    if world > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
