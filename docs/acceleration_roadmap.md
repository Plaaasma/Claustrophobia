# Acceleration Roadmap — Quoridor AlphaZero (prod3 era)

*Synthesized 2026-07-01 from 40+ brainstormed ideas, each adversarially verified twice (mechanism + cost). Only ideas that survived both verdicts are ranked as CONFIRMED; the best refuted ideas appear in the Contested appendix with revisit-if conditions. All gain numbers below are the REVISED (post-verification) estimates, not the original pitches.*

---

## 1. Executive summary

Six ideas survived adversarial verification. They cluster into two tracks that stack multiplicatively:

**Track A — throughput (the 20–50x gap vs Ishtar/kkyyaa):**
- **Playout-cap rebalance** (cheap_sims 300→100–128): ~**1.5–1.7x** self-play games/s on pure generators, config-only, day-one.
- **Fast inference backend on the idle GB10 tensor cores**: TensorRT via the proven 3-function C ABI (M effort, ~**1.8–3x** self-play) as the probe, with the **sm121 v2 hand-port** (L effort, **2.5–3.5x** per GB10) as the fallback if TRT lands under 3x forward. This is the single highest-leverage item — torch fp16 regresses ~4x on sm_121 and the fuser is broken, so a custom/compiled path is the *only* route to the ~125 TFLOPS sitting idle on both Sparks.

Compounded, Track A is a realistic **~4–6x fleet datagen multiplier** (25 → 100–150 games/min class), closing roughly half the throughput gap in log terms for one config edit + one M/L engineering effort.

**Track B — measurement (spend recovered GPU wisely, never eat another silent regression):**
- **Eval gate cut** (800→512 sims + one-sided futility stop): recovers **~15–22% of Spark1 per-cycle GPU**, S effort.
- **Opening-pair gating with pentanomial pair-SPRT**: ~1.5–2x fewer eval games *and* fixes the start-position white-bias blindness (a harakiri-as-black regression currently passes the gate).
- **Per-promotion absolute-strength sentinels** (frozen 16x192 warm-start anchor + automated Ishtar-Short probe): regression detection latency days → 1–3 promotion cycles. The warm-start-forgetting incident is the documented cost bound.

**Three landmines found during verification** (do these *not*-things first):
1. **Do NOT flip `eval_tt: true` in production** — `tt_key` (mcts.rs:414-425) folds both wall lanes into one 64-bit lane; 64 systematic single-wall H/V collisions were *empirically confirmed* from legally reachable positions. A flip would silently inject wrong priors (including illegal actions) into live trees. Key fix is a hard prerequisite.
2. **The Jul-6 prod3 rebuild silently dropped the `nn-tf32` feature** (verified via cargo fingerprints on Spark1). Convs were TF32-allowed by libtorch default anyway, so no big loss — but rebuild with the feature restored as hygiene.
3. **`selfplay.tau_init` does NOT affect Gumbel-selected full moves** — the production path plays the sequential-halving winner directly; the Ishtar "temperature 1.1" recipe requires a code change in the Gumbel branch, not a config edit.

---

## 2. Ranked roadmap

Ordering = revised-gain-per-effort. Effort tiers: S (≤1 day), M (days), L (1–2 weeks).

### Tier 1 — "This week" (S effort, config-level, live-run safe)

#### 1.1 Rebalance playout-cap randomization: cheap_sims 300 → 100–128 ✅ CONFIRMED
- **What:** Keep `full_search_prob=0.25` / `n_sims=512`; drop `selfplay.cheap_sims` to 100–128 (KataGo's own point is 600/100). Cheap moves record NO samples (pinned by test, selfgame.rs:1406-1431) — 64% of self-play compute currently buys zero training data. Solver floor (mate-in-1 + race solver + forced-mate prover, selfgame.rs:747-790) bounds cheap-move blunders in a way KataGo never had.
- **Files:** live prod3 `.kv` on Spark1 (NOT this checkout's production2.kv); `QUORIDOR_CHEAP_SIMS` env on Spark2 + 4070 Ti generators (gen_selfplay.rs:98-104).
- **Gain (revised):** ~1.5–1.7x self-play games/s on pure generators; ~1.3–1.5x end-to-end on Spark1. **WARNING:** verified only against the *stated* 512/300 regime — the on-disk production2.kv reads 256/150; **read the actual Spark1 config first** (if it's 256/150 the same edit yields only ~1.27x).
- **Risk:** weaker steering → slightly worse z targets. One-line revert; samples come only from untouched 512-sim Gumbel searches.
- **Verify:** `selfplay_phase games_per_sec` event (orchestrate.rs:1539-1556); watch win_p0_fraction / mean_plies for 2–3 eval cycles. Stage on generators via env vars BEFORE touching the trainer (trainer restart flushes the in-RAM 600k buffer).

#### 1.2 Eval gate cut: n_sims 800→512 + ONE-SIDED futility stop ✅ CONFIRMED
- **What:** (a) `eval.n_sims` 800→512 (matches self-play full-search sims; production2.kv:107's own comment says they should match — the value drifted). (b) In the SPRT chunk loop (orchestrate.rs:1727-1743), add a **one-sided** futility rule: from the 40-game boundary, if `LLR < 1.0 AND win_rate < threshold`, accept H0 early. Non-promotion is the safe default — the same net re-gates 6 iters later. ~6 lines; pre-drawn pair_seeds (orchestrate.rs:1672) mean early stops cannot desync eval_rng.
- **Gain (revised):** ~2.3–3x mean eval cost on the modal (exhausting) gate ≈ 15–22% of Spark1 per-cycle GPU recovered. The verifiers' math: an equal challenger's LLR drifts only ~0.02 nats/game, so near-equal anchored-regime gates routinely burn all 100 games — the modal eval *is* the worst-case eval.
- **Critical detail:** the rule must be **one-sided** (`LLR < 1.0`), not `|LLR| < 1.0` — the two-sided band misses the largest mass of grinding near-equal walks and halves the futility factor.
- **Risk:** a genuinely-better-but-noisy challenger delayed one gate cycle (~self-correcting). Deployment needs a trainer restart (600k in-RAM buffer lost) — **bundle with the next planned restart**.

#### 1.3 Hygiene bundle (hours, do opportunistically)
- Rebuild Spark binaries with `--features nn-tf32` (silently dropped in the Jul-6 rebuild; ~1.0–1.05x, but restores the intended build).
- Un-stale torch_pipe.cpp's hardcoded PLANES=7/ACTIONS=140 (footgun removal only — verified ~0% gain on GB10; graph replay requires n==b_max which production never hits).
- 1-hour mctsbench A/B of two-cohort pipelining on Spark2 (`b_max = half of in-flight`): verified safe, expected ~1.15–1.4x today, genuinely grows after a fast backend. Cheap enough to just measure.

### Tier 2 — "Next run boundary" (M effort)

#### 2.1 TensorRT backend via the proven 3-function C ABI (GB10-first) ✅ CONFIRMED — *the go/no-go probe for the whole backend track*
- **What:** ONNX-export QuoridorNet minus AuxHead (~40 lines beside export_torchscript.py); build fp16 plans with trtexec (dynamic-shape profiles — production serves ragged 1..b_max coalesced batches, NOT static b_max); thin C++ shim exposing exactly `quoridor_engine_{create,forward,destroy}` (the ABI src/nn_sm121.rs:45-67 already consumes); add `AnyEvaluator::Trt` (parallel.rs:58-106 is backend-agnostic). Reuse gen_states N=8192 decision-equivalence gate (already 16-plane/209-action — the "140" in its comments is stale text).
- **Before crediting TRT:** flip the already-in-tree `QUORIDOR_FP16`/NHWC/CUDA-graph flags in nn.rs and re-bench on the 16x192 net — the zero-effort baseline (the fp32 pin dates from the 8x64 memory-bound era). Expect little on GB10 given the documented sm_121 regressions, but it takes an afternoon.
- **Gain (revised):** 2–4x forward vs fp32 eager on GB10 → ~1.8–3x self-play games/s (the 11.6M net is forward-dominated). Meaningful tail risk of only ~2x given sm_121 TRT kernel maturity. **Descope Windows/4070 Ti** (already runs torch fp16+NHWC; marginal ~1–1.5x — best-effort later).
- **Decision rule:** **≥3x forward on GB10 ⇒ the sm121 hand-port (3.1) becomes optional. <3x ⇒ commit to 3.1.**
- **Risk:** aarch64 TRT wrangling; minutes-per-promotion plan rebuild (vs sm121's seconds) needs fallback wiring in orchestrate.rs's maybe_refresh pattern; not bit-reproducible (contract already only "numerically close" per parallel.rs:25-33).
- **Verify:** N=8192 masked-argmax + value-tolerance gate, then 100–200 game SPRT vs torch champion, then Ishtar-Intuition spot check (anchored-regime precedent).

#### 2.2 Opening-pair gating with pentanomial pair-SPRT ✅ CONFIRMED
- **What:** (a) one-off builder replaying 2–6-ply prefixes from runs/openings/human_openings.jsonl (skip theory.md qf-coded openings — no decoder exists), champion-Q-filtered to 64–128 roughly-even starts; (b) `starts: &[GameState]` through run_parallel_eval_match (single hardcoded GameState::start() at parallel.rs:834; play_eval_game_batched already accepts arbitrary starts, eval.rs:233); (c) per-pair outcomes → fishtest pentanomial [LL,LD,WL+DD,WD,WW], generalize gsprt_llr (eval.rs:491-506) to pair units **with variance regularization** (naive small-n pentanomial variance under CRN is overconfident — add a simulation check).
- **Gain (revised):** ~1.5–2x fewer eval games on decisive gates (~10–15% loop wall-time); the *primary* payoff is fidelity — startpos-only trinomial gating is structurally weak on black-side play (62–75% white bias per community data), so black-side regressions are near-invisible today. Prerequisite-quality for everything downstream. Drop the original "4–5x compound" claim (double-counted 1.2).
- **Risk:** a badly filtered opening set ADDS variance; the identical-nets calibration does NOT validate balance (identical nets split 1-1 from any start) — add a cross-net decisive-pair-rate check. Keep ~10% startpos pairs for continuity.

#### 2.3 Per-promotion absolute-strength sentinels ✅ CONFIRMED
- **What:** On champion.pt mtime change (champion_watcher.sh pattern): LOCAL — 10 pairs vs frozen anchors at 512 sims via run_parallel_eval_match on Spark2/4070 Ti (**primary anchor = the 16x192 warm-start snapshot**; the 12x128 is already near-saturated at 93.5% and ceremonial). EXTERNAL — headless Node probe vs Ishtar-Short 3200 visits (port the protocol logic out of browser-bound online_engine.js — it uses window globals; the verified handshake/setposition/glendenning stack in ISHTAR.md is real), 8–10 color-swapped pairs per promotion, logged to runs/ishtar_ladder.jsonl + event stream. Fallbacks: Titanium bridge, gorisanson, frozen nets (Ishtar just returned from a 3-week outage — treat uptime as conditional).
- **Gain (revised):** regression detection days → 1–3 promotion cycles (hours for >2σ / >20-point drops at 20 games; smaller forgetting-class drops need 2–3 cycles of trend). ~0% trainer overhead; never gates, so validation cost ≈ nil. The external leg carries the signal for the *actual* incident class (external regression while self-metrics climbed).
- **Note:** no "gate_worker" exists on Spark2 — clone the generator.sh watcher pattern instead.

#### 2.4 At-the-next-restart config bundle (piggyback, don't restart for these)
When the trainer next restarts anyway (e.g. for 1.2), bundle the survivable ideas whose standalone deployment cost was their refutation:
- **Staged LR raise 1e-4 → 2e-4** (production2.kv:91-92 documents 3e-4 as the converged-champion resume convention; go one notch, gate on sentinels (2.3), with rollback-to-last-validated-checkpoint — dropping LR alone does not undo iterate damage).
- **Coarse dripper taper** 50→35→25% gated on sentinel stability (hard floor ≥15%), **coupled with buffer growth 600k→1.2M** (without growth, fresh-sample reuse climbs past the ≤3-lifetime-epoch overfit band).
- **Sample-reuse governor** `steps = clamp(R·fresh/batch, min, max)`, R≈10–16 — insurance against outage-driven reuse spikes to ~40x; decide first whether dripper shards count as "fresh" (they're ~50% of ingest).

### Tier 3 — Strategic (L effort)

#### 3.1 sm121 custom CUDA engine port to 16x192 / 16-plane / 209-action ✅ CONFIRMED — *conditional on 2.1's gate*
- **What:** Parameterize engine.cu's hardcoded dims (engine.cu:42-50); add GPoolBias kernel (avg+max pool → Linear(2C→C) → bias-add, network.py:247-264) and the conv policy head (two 1x1 convs, BN folds) + conv value head; rework the 472-line exporter (currently hard-refuses non-64x8). Rust side ~zero changes: nn_sm121.rs is dimension-agnostic, select_evaluator auto-picks on GB10 with torch fallback, parity harnesses exist. fp32 mode first, then fp16-TC with the NFP32 tail-block dial as the drift escape hatch (re-prove argmax-equivalence at 16 blocks).
- **Gain (revised):** 2.5–3.5x self-play games/s per GB10 (Spark2 full; Spark1 diluted by train-step share) → farm ~100–150 games/min. Note the honest evidence base: the "3.5x self-play" citation was a records-nothing bench; the live orchestrator deployment on the old net realized 1.9x — but the 16x192 net is forward-pinned, so forward speedup now translates ~1:1. Floor ~low-2x if fp16 drift forces several fp32 tail blocks.
- **Risk:** 1–2 weeks nvcc; kernel bugs (mitigated by fp32-first + existing parity gates + 100–200 game SPRT).

#### 3.2 Post-backend enablers (sequence AFTER 2.1/3.1 lands — verified near-worthless before)
- **Encode/mask offload from the server thread**: measured only ~10us/state (~1.5–3ms per 128-batch = 4–8% today), but becomes 20–35% of the cycle behind a 3x backend. Do the **S-effort scoped-thread parallel encode inside eval_into** (disjoint pinned rows, byte-exact gate stays green) — NOT the zero-copy ring redesign.
- **Batch-geometry re-sweep + two-cohort at scale**: workers/batch_l/b_max sweep on Spark2 (mean_batch already logged to wandb); the 512–1024 batch claim only pays on a fast backend.
- **Resident Spark2 generator loop**: only 2–5% as designed (warmup measured at 2.8s, not 10–20s; the 45s/shard throttle dominates) — revisit only when trainer consumption rises enough to delete the throttle.

---

## 3. Highest-leverage item + top-5 execution order

**Single highest-leverage item: the GB10 inference backend track (2.1 → 3.1).** Every roofline probe agrees the two Sparks' tensor cores are idle behind a broken torch-sm_121 stack, and it's the only lever with a verified 2.5–3.5x on the resource that bounds everything else (fresh samples). It also *unlocks* the contested enablers (encode offload, batch scaling, two-cohort) whose gains were verified to be conditional on it.

**Execution order (top 5):**
1. **PCR rebalance (1.1)** — day 1. Read the live Spark1 config first; stage via env on Spark2/4070 Ti before the trainer. Immediate ~1.5–1.7x datagen.
2. **Eval cut + one-sided futility (1.2)** — this week; the code is ~6 lines now, deploy bundled with the next trainer restart (buffer is in-RAM only).
3. **TensorRT GB10 probe (2.1)** — start immediately in parallel (it's off-trainer work); afternoon-one is the free nn.rs fp16/NHWC/graph flag A/B, then the ONNX→TRT shim. Its ≥3x gate decides item 5.
4. **Measurement track (2.2 + 2.3)** — opening-pair gating and sentinels, buildable on the Windows box/Spark2 without touching prod3; they must be live BEFORE spending recovered throughput on training-side changes (LR raise, taper), or we re-run the forgetting incident blind.
5. **sm121 v2 port (3.1)** — commit the 1–2 weeks only if TRT lands <3x forward on GB10; otherwise bank TRT and redirect the time to the post-backend enablers (3.2).

Expected compound from 1+3/5 alone: **~4–6x fleet self-play throughput** (25 → 100–150 games/min class), plus ~15–20% Spark1 GPU recovered from the gate, with the measurement track converting that into *trustworthy* Elo progress.

---

## 4. Contested appendix (refuted, but with salvageable insight — revisit-if)

| Idea | Why refuted | Salvage / revisit-if |
|---|---|---|
| **Eval-TT enablement** | `tt_key` folds wall_h^rotl(wall_v,31) — 64 systematic legal-position collisions *empirically confirmed*; the identity test (constant-value evaluator) cannot detect corruption. Gain also overstated (~1.05–1.15x). | Fix key to full identity (168-bit tuple / real Zobrist) + collision-sensitive test = M. Then flip + persist per-game. Revisit-if: after backend lands (eval reduction matters more when forwards are cheap) or before the DAG idea. |
| **Encode offload / flood cache / alloc churn** | Measured ~10us/state encode = 4–8% of cycle today, not 10–20%; flood cache capped at 1.5x on 60% of that; allocs ~0.5M/s not >5M/s. | S-effort scoped-thread encode parallelization ONLY, sequenced after backend (see 3.2). Flood cache and alloc pooling: drop unless post-offload profiles say otherwise. |
| **Two-cohort / batch 512–1024** | Duty-cycle math held but encode serialization + fp32 batch-256 saturation cap it at ~1.2–1.6x today; big-batch benefit needs the fast backend. | Run the 1-hour Spark2 A/B now (safe, invariance-gated); full value post-backend. |
| **Gumbel faithful SH allocation** | Bug is real (PUCT starvation + q_of=-inf drops), fix is ~S; but the 1.6x headline smuggled in ungated sims cuts, and the completed-Q target is already partially correct. | Do the fix as a quality patch (min-visit round-robin under root_allowed, rank unvisited by g+logit). Gate any 512→256 cut on sentinels + external anchor, expect ≤1.2x. |
| **Anti-harakiri (Ka blend + atanh recentering)** | Blend half is sound; recentering is research-tier (never validated anywhere, breaks resign + tree-reuse scale mixing), and v0 doesn't exist on reuse paths. | Ship the **blend only**, eval/gating surface first (eval.rs:304-306 fresh root works as designed), off-by-default. Validation needs lost-position-seeded pairs — piggyback on 2.2's opening infrastructure. |
| **cpuct log-scaling + FPU sweep** | Log term is ~inert at 3200 visits (Δc≈0.15·c_factor); 200-game/point sweep is underpowered for the claimed Elo. | Real finding: FPU is OFF (NaN) on play/eval surfaces — a flat c_puct/FPU sweep at 3200 via the asym harness is virgin territory worth ~+10–30 Elo; the log form only matters at 100k+ deep thinks. |
| **Race-solver leaf oracle / wall-proof certificate / df-pn / low-wall tablebase / oracle datagen / solver-on-full-searches / solver-aware selection** | Shared root cause: root-level exact solvers are ALREADY live on every surface, so each idea's marginal is the leaf-over-root delta (+5–25 Elo class, not +85); certificate has a blockade-soundness hole (wall-as-tempo camping) its proposed fuzz oracle (reserves zeroed) cannot catch; df-pn's tsume-shogi gains don't transfer to full-wall AND nodes. | Ordered salvage: (1) leaf race-table cache (M, best of the class, +10–40 Elo endgame); (2) certificate as **play-surface veto only** with an interception guard, never datagen; (3) FxHash swap + fire/abort counters on the existing prover (XS). Skip df-pn/tablebase until counters prove budget (not proof scarcity) binds. |
| **Deep-prefix human seeding** | +72 Elo analog overstated (10% dose into an anchored 50%-dripper regime; 3% book already live; effect below current gate resolution). | Still cheap and dose-bounded: S/M, +10–30 self-Elo class, do it when 2.2's measurement exists to see it. Drop the puzzle-curriculum sub-piece (positions lack move histories). |
| **Zero-Ink alliance** | "+450 warm-start-class" conflated distillation-at-init with a bounded foreign drip from a ~peer-strength 10x96 net; dripper channel doesn't exist as claimed; ONNX ladder needs his .NET/TRT engine. | **Do the S-M prototype**: converter for the on-disk 40k zip (his 209-action layout is IDENTICAL to ours), offline eval only; defer live drip until a fork lane exists. Ladder = separate M contingent on runnable binaries. |
| **Spark2 fishtest lane** | 5–10x counted raw runs, not trusted verdicts (RL run-level variance needs baseline + replicate ⇒ ~2–3x); anchor ladder fragile to encoder changes (12x128 anchor is 14-plane-era). | Build the thin SPRT wrapper (gsprt_llr is pub but the eval bin hardcodes sprt:false) and use as a coarse loser-killer at 2–3x validation throughput once Track A restores datagen headroom. |
| **bf16 autocast training / train-batch 1024** | Mechanically verified (autocast intercepts traced modules — tested), but GB10 fp32 is memory-bound/plateaued: batch scaling ~1.05–1.3x, bf16 ~50% chance of another sm_121 kernel fallback; train is only ~12–17% of iter wallclock. | Half-day probes each, benched on the pretrain bin, deploy only on success; never worth an lr change on the anchored run by themselves. |
| **Surprise-weighted replay / ownership aux head / net2net growth** | All fail on live-run economics: format v3 migrations, anchored-mix erosion, or (net2net) misreading the incident — forgetting happened *during training after* a 93.5% init, so surgery doesn't remove the anchor regime, and KataGo actually used distill-on-existing-data. | Bundle at the **next net generation / format revision**: stamp final-wall targets on new games now (cheap), add the head + weighting at the next warm start; corpus archiving already makes the next jump's datagen ~free. |
| **Multi-GPU wave sharding / transposition DAG / tree-reuse in eval / time manager / temperature 1.1 / resident loop / mirror-TT** | Wrong regime (3200-visit waves are 8 leaves; DAG blocked by tt_key + net-quality-bound ladder; no game clock exists; tau doesn't touch Gumbel; throttle dominates; ~1–3% caps). | Revisit multi-GPU + DAG only at the 100k+-sim analysis/ladder stage after net quality is competitive; temperature needs a Gumbel-branch code change if ever. |

---

*Verification provenance: every entry above traces to two independent adversarial verdicts run against the actual codebase (line-cited) and, where noted, empirical microbenchmarks (encode timing, tt_key collision probe, autocast trace test, GB10 build fingerprints). Revised gains supersede original pitch numbers throughout.*
