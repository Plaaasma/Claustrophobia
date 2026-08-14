//! Phase 4.1 — self-play sample format + serialization (std-only).
//!
//! A self-play game is recorded as a flat list of [`Sample`]s, one per searched
//! (pre-move) position: the canonical encoded tensor, the MCTS visit-count policy
//! target, the player to move, and (filled on game completion) the value target.
//!
//! ## Value targets are OWN-PERSPECTIVE and zero-sum
//! [`assign_values`] stamps each sample with the outcome from THAT sample's own
//! `player`'s point of view: a winner's positions get `+1`, the loser's `-1`, a
//! capped draw `0`, and a goal-distance-scored cap a symmetric `±score`. The last
//! recorded sample is the pre-winning position whose `player` IS the winner, so it
//! correctly receives `+1`.
//!
//! ## std-only / ALWAYS compiled
//! This module carries zero external deps and depends only on
//! `action`/`encode`/`state`/`bitboard` (NOT `mcts`, NOT `nn`): it must build and
//! unit-test under plain `cargo test` with no libtorch. The MCTS-driven game
//! runner that PRODUCES these samples lives in [`crate::selfgame`].

use crate::bitboard::flood_step;
use crate::encode::{
    encode20_into, reconstruct_state, PLANES, PLANES20, PLANE_SIZE, TENSOR_LEN20,
};
use crate::{encode_into, GameState, ACTION_COUNT, GOAL, TENSOR_LEN};

use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;

/// One self-play training example: a searched position plus its policy/value
/// targets. The policy shape is type-enforced by [`ACTION_COUNT`]; the state
/// tensor is `planes * 81` f32 with `planes ∈ {16, 20}` — a RUN-LEVEL property
/// (asserted at construction, carried by the slice length).
#[derive(Clone)]
pub struct Sample {
    /// Canonical CHW encoded state (side-to-move perspective), length
    /// [`TENSOR_LEN`] (16-plane) or [`TENSOR_LEN20`] (20-plane wall-saliency).
    pub state: Box<[f32]>,
    /// MCTS visit-count policy target over the [`ACTION_COUNT`] canonical actions;
    /// `0.0` on every illegal action.
    pub policy: [f32; ACTION_COUNT],
    /// Side to move at this position (`0` or `1`).
    pub player: u8,
    /// Outcome target from THIS sample's own player's perspective. `0.0` until
    /// [`assign_values`] fills it on game completion.
    pub value: f32,
    /// AUXILIARY training targets, filled at game completion:
    /// `[0]` moves-left (plies to game end / [`AUX_MOVES_LEFT_NORM`], clamped),
    /// `[1]` FINAL-position race differential from this sample's player's
    /// perspective (`(d_opp - d_own) / DIST_NORM` at the last position, clamped
    /// to [-1, 1]). Auxiliary heads regress these — extra gradient signal per
    /// position at negligible inference cost.
    pub aux: [f32; 2],
}

impl Sample {
    /// Record a searched position with the CLASSIC 16-plane encoding: encode
    /// `state`, scatter the (action, prob) `policy_pairs` into a zeroed policy
    /// vector, copy the side to move. `value` is a placeholder `0.0`, set later
    /// by [`assign_values`]. Planes-aware call sites use [`Sample::record_planes`].
    pub fn record(state: &GameState, policy_pairs: &[(usize, f32)]) -> Sample {
        Sample::record_planes(state, policy_pairs, PLANES)
    }

    /// [`Sample::record`] with an explicit RUN-LEVEL plane count: `16` encodes
    /// via [`crate::encode_into`], `20` via [`crate::encode20_into`] (v20
    /// wall-saliency). Any other value panics loudly — silently defaulting
    /// would masquerade as a wrong-shape net at first forward. `planes` is
    /// threaded from config (read once from `planes_from_env()` at generator
    /// init), never from the env per call.
    pub fn record_planes(state: &GameState, policy_pairs: &[(usize, f32)], planes: usize) -> Sample {
        let mut s = vec![0.0f32; planes * PLANE_SIZE].into_boxed_slice();
        match planes {
            PLANES => encode_into(state, &mut s),
            PLANES20 => encode20_into(state, &mut s),
            other => panic!("Sample::record_planes: planes must be 16 or 20, got {other}"),
        }
        let mut policy = [0.0f32; ACTION_COUNT];
        for &(a, p) in policy_pairs {
            policy[a] = p;
        }
        Sample {
            state: s,
            policy,
            player: state.side,
            value: 0.0,
            aux: [0.0; 2],
        }
    }

    /// This sample's plane count, derived from the tensor length (`len / 81`).
    #[inline]
    pub fn planes(&self) -> usize {
        self.state.len() / PLANE_SIZE
    }

    /// Re-encode a 16-plane sample as its 20-plane (v20 wall-saliency)
    /// equivalent: invert the canonical tensor back to the board-frame
    /// [`GameState`] ([`reconstruct_state`]), VALIDATE the reconstruction by
    /// re-encoding 16p and comparing bit-for-bit against the stored tensor
    /// (zero tolerance for silent drift — the `reencode20` convention), then
    /// emit the [`crate::encode20`] tensor. Policy/player/value/aux carry over
    /// verbatim (the position is identical; only the encoding widens).
    ///
    /// Returns `None` for a malformed tensor, a failed bit-exact validation, or
    /// a sample that is not 16-plane. Backs the trainer's ingest conversion of
    /// legacy/farm 16p shards into a 20p run.
    pub fn to_planes20(&self) -> Option<Sample> {
        if self.state.len() != TENSOR_LEN {
            return None;
        }
        let st = reconstruct_state(&self.state, self.player)?;
        let mut re16 = [0.0f32; TENSOR_LEN];
        encode_into(&st, &mut re16);
        if re16
            .iter()
            .zip(self.state.iter())
            .any(|(a, b)| a.to_bits() != b.to_bits())
        {
            return None; // reconstruction does not round-trip — drop, never guess
        }
        let mut s20 = vec![0.0f32; TENSOR_LEN20].into_boxed_slice();
        encode20_into(&st, &mut s20);
        Some(Sample {
            state: s20,
            policy: self.policy,
            player: self.player,
            value: self.value,
            aux: self.aux,
        })
    }
}

/// Convert a whole shard's samples from 16-plane to 20-plane via
/// [`Sample::to_planes20`], returning `(converted, dropped)` — `dropped`
/// counts samples whose reconstruction failed bit-exact validation (matches
/// `reencode20`'s drop-and-count policy). Samples already 20-plane are passed
/// through untouched. Used by the trainer's ingest path when the run is 20p
/// and an external shard is 16p.
pub fn samples_to_planes20(samples: Vec<Sample>) -> (Vec<Sample>, usize) {
    let mut out = Vec::with_capacity(samples.len());
    let mut dropped = 0usize;
    for s in samples {
        if s.state.len() == TENSOR_LEN20 {
            out.push(s);
        } else if let Some(c) = s.to_planes20() {
            out.push(c);
        } else {
            dropped += 1;
        }
    }
    (out, dropped)
}

/// The terminal/cap outcome of a self-play game, used to assign value targets.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum GameResult {
    /// Player `w` reached its goal row.
    Win(u8),
    /// The move cap was hit; scored as a draw (`0` for everyone).
    CapDraw,
    /// The move cap was hit; scored by goal-distance, `score_p0` from P0's view
    /// (P0 closer to its goal => positive). See [`cap_goal_distance_score`].
    CapGoalDistance { score_p0: f32 },
}

/// Stamp each sample's value target from its OWN `player`'s perspective (zero-sum):
/// a win is `+1` for the winner's positions and `-1` for the loser's; a capped
/// draw is `0`; a goal-distance cap is `+score_p0` for P0's positions and
/// `-score_p0` for P1's. Undiscounted (`gamma = 1`) — see
/// [`assign_values_discounted`] for the "win faster" variant.
pub fn assign_values(samples: &mut [Sample], result: GameResult) {
    assign_values_discounted(samples, result, 1.0)
}

/// [`assign_values`] with a per-ply DISCOUNT on decisive results — the
/// "win-faster" training signal. Sample `i`'s win/loss target is scaled by
/// `gamma^(T-1-i)` where `T-1` is the final searched position: the position that
/// delivers the win keeps its full `±1`, and positions further from the end decay
/// toward 0. This gives the value head a gradient the pure ±1 target lacks — a
/// win in 20 is now worth more than a win in 80 — so search learns to CONVERT
/// winning positions instead of shuffling (the classic AZ blind spot; Lc0's
/// moves-left head and KataGo's score utility answer the same problem).
///
/// `gamma >= 1.0` (and non-finite gamma) is EXACTLY the undiscounted assignment —
/// bit-identical to the historical [`assign_values`], preserving every byte-level
/// determinism contract when the knob is off. Cap outcomes (draw / goal-distance
/// proxy) are deliberately NOT discounted: they are heuristic adjudications, not
/// observed wins, and ply-decaying them would just blur the proxy.
///
/// INTERACTION — resignation: discounted values also come OUT of the value head
/// once trained, so a "certainly lost but far from mate" position reads above
/// `-1` (e.g. `-gamma^40`). Loosen `resign.threshold` accordingly (e.g. `-0.80`
/// at `gamma = 0.99` ≈ resign when the loss is within ~22 plies).
/// Ply-aware variant of [`assign_values_discounted`] for SPARSE sample sets
/// (playout-cap randomization records only a fraction of moves): each sample's
/// discount uses its REAL distance to the game's end,
/// `gamma^(total_plies - 1 - sample_ply)`, not its index in the sample vector.
/// With dense samples (`plies == 0..T`, `total_plies == T`) this is exactly the
/// legacy exponent, so the two functions agree on the historical data path.
/// `plies` must be parallel to `samples` (panics otherwise).
pub fn assign_values_discounted_at(
    samples: &mut [Sample],
    plies: &[u32],
    total_plies: u32,
    result: GameResult,
    gamma: f32,
) {
    assert_eq!(samples.len(), plies.len(), "plies must parallel samples");
    let discounted = gamma.is_finite() && gamma < 1.0;
    for (s, &p) in samples.iter_mut().zip(plies) {
        debug_assert!(p < total_plies);
        s.value = match result {
            GameResult::Win(w) => {
                let z = if s.player == w { 1.0f32 } else { -1.0f32 };
                if discounted {
                    z * gamma.powi((total_plies - 1 - p) as i32)
                } else {
                    z
                }
            }
            GameResult::CapDraw => 0.0,
            GameResult::CapGoalDistance { score_p0 } => {
                if s.player == 0 {
                    score_p0
                } else {
                    -score_p0
                }
            }
        };
    }
}

pub fn assign_values_discounted(samples: &mut [Sample], result: GameResult, gamma: f32) {
    let discounted = gamma.is_finite() && gamma < 1.0;
    let t = samples.len();
    for (i, s) in samples.iter_mut().enumerate() {
        s.value = match result {
            GameResult::Win(w) => {
                let z = if s.player == w { 1.0f32 } else { -1.0f32 };
                if discounted {
                    // T-1-i plies between this position and the final searched one.
                    z * gamma.powi((t - 1 - i) as i32)
                } else {
                    z
                }
            }
            GameResult::CapDraw => 0.0,
            GameResult::CapGoalDistance { score_p0 } => {
                if s.player == 0 {
                    score_p0
                } else {
                    -score_p0
                }
            }
        };
    }
}

/// Shortest path in PAWN STEPS from `pawn_cell` to any cell of `goal`, ignoring
/// the opponent (the standard Quoridor "distance to goal"). Layered flood-fill
/// from the pawn's cell; returns the first layer that touches `goal`, or `None`
/// if the goal is walled off (cannot happen in a legal Quoridor position, where a
/// path is always guaranteed).
pub fn goal_distance(pawn_cell: u8, goal: u128, hblock: u128, vblock: u128) -> Option<u32> {
    let mut f = 1u128 << pawn_cell;
    let mut d = 0u32;
    loop {
        if f & goal != 0 {
            return Some(d);
        }
        let nf = flood_step(f, hblock, vblock);
        if nf == f {
            return None; // closure reached without touching the goal
        }
        f = nf;
        d += 1;
    }
}

/// Normalizer for the moves-left auxiliary target (`aux[0]`), matching the
/// production move cap's order of magnitude.
pub const AUX_MOVES_LEFT_NORM: f32 = 100.0;

/// Divisor mapping a goal-distance lead (in pawn steps) onto `[-1, 1]` for the
/// capped-game score. Larger => a gentler, less saturated score.
pub const CAP_DIST_SCALE: f32 = 8.0;

/// Score a move-capped position from P0's perspective by the goal-distance lead:
/// `(d1 - d0) / CAP_DIST_SCALE` clamped to `[-1, 1]`, where `d0`/`d1` are each
/// player's distance to its own goal. P0 closer to its goal (smaller `d0`) yields
/// a positive score that favors P0.
///
/// NOTE: tempo / side-to-move is deliberately IGNORED — this is a coarse heuristic
/// for the early, noisy self-play games that hit the move cap, not an exact eval.
pub fn cap_goal_distance_score(state: &GameState) -> f32 {
    let d0 = goal_distance(state.pawn[0], GOAL[0], state.hblock, state.vblock).unwrap_or(81);
    let d1 = goal_distance(state.pawn[1], GOAL[1], state.hblock, state.vblock).unwrap_or(81);
    ((d1 as f32 - d0 as f32) / CAP_DIST_SCALE).clamp(-1.0, 1.0)
}

/// Per-game bookkeeping for the serialization manifest: where a game's samples
/// start in the flattened array, how many it has, and its result.
#[derive(Clone, Copy, Debug)]
pub struct GameMeta {
    /// Index of the game's first sample in the flattened `samples` slice.
    pub start_index: usize,
    /// Number of samples (= plies recorded) in the game.
    pub n_moves: usize,
    /// The game's terminal/cap result.
    pub result: GameResult,
}

/// The label convention a shard's targets were computed under — the stamp
/// data_audit S3 demands in every shipped manifest. Six of the audit's top ten
/// findings were one failure: FOUR conventions landed in one gradient step and
/// none was recorded in the file. The stamp is taken AS A PARAMETER by
/// [`write_samples_stamped`] (never read from `std::env` at write time: the
/// trainer's own self-play reads `production*.kv`, so an env read would stamp
/// defaults while the knobs are set elsewhere).
///
/// The READER tolerates absence ([`read_label_convention`] returns `None` on
/// legacy shards); enforcement (quarantine on mismatch) is the R1 cert slot,
/// not this struct.
#[derive(Clone, Debug, PartialEq)]
pub struct LabelConvention {
    /// Value discount γ (`GameConfig::value_discount`).
    pub gamma: f32,
    /// Q/Z mixed value target weight (`GameConfig::q_mix`).
    pub q_mix: f32,
    /// KataGo forced-playout / policy-pruning k (`GameConfig::forced_k`; 0 = off).
    pub forced_k: f32,
    /// Exact oracle labels active (`QUORIDOR_EXACT_LABELS=1`).
    pub exact_labels: bool,
    /// Recorded tensor plane count (16 classic | 20 v20).
    pub planes: usize,
    /// Full-search simulations per recorded move.
    pub n_sims: u32,
    /// Resignation trigger threshold.
    pub resign_threshold: f64,
    /// Resign holdout fraction (games played to the natural end).
    pub playout_fraction: f64,
    /// Policy-target mode: `"visits"` (the visit-count distribution — every
    /// legacy shard) or `"completed_q"` (the Gumbel completed-Q improved
    /// policy — `GameConfig::gumbel_m` / `QUORIDOR_GUMBEL_TARGETS`). BACKWARD
    /// COMPAT: a stamp missing this field (every pre-completed-Q manifest)
    /// reads back as `"visits"` — see [`read_label_convention`].
    pub policy_target: String,
    /// Search driver that produced the recorded targets: `"tree"` (the
    /// classic tree search — every legacy shard) or `"mcgs"` (the
    /// Monte-Carlo GRAPH driver, `QUORIDOR_MCGS_DRIVER=1`). BACKWARD COMPAT:
    /// a stamp missing this field (every pre-MCGS manifest) reads back as
    /// `"tree"` — see [`read_label_convention`].
    pub search_driver: String,
    /// Short git sha of the writing binary (`QUORIDOR_BUILD_SHA` via build.rs;
    /// "unknown" on non-git checkouts, e.g. the scp-synced spark boxes).
    pub git_sha: String,
}

impl LabelConvention {
    /// The manifest JSON object for this stamp (hand-formatted, house style).
    /// `{:?}` on floats is the shortest round-trip repr, so
    /// [`read_label_convention`] recovers every field bit-exactly.
    fn to_json(&self) -> String {
        format!(
            "{{\"gamma\": {gamma:?}, \"q_mix\": {q_mix:?}, \"forced_k\": {forced_k:?}, \
             \"exact_labels\": {exact}, \"planes\": {planes}, \"n_sims\": {n_sims}, \
             \"resign_threshold\": {rt:?}, \"playout_fraction\": {pf:?}, \
             \"policy_target\": \"{pt}\", \"search_driver\": \"{sd}\", \"git_sha\": \"{sha}\"}}",
            gamma = self.gamma,
            q_mix = self.q_mix,
            forced_k = self.forced_k,
            exact = self.exact_labels,
            planes = self.planes,
            n_sims = self.n_sims,
            rt = self.resign_threshold,
            pf = self.playout_fraction,
            pt = self.policy_target,
            sd = self.search_driver,
            sha = self.git_sha,
        )
    }
}

/// Serialize `samples` to `dir` as four flat little-endian blobs plus a JSON
/// manifest, mirroring the `gen_states` house style (raw `to_le_bytes`, hand-
/// formatted manifest, no serde). Files written (under `<prefix>_`):
/// `states.bin` (`planes*81` f32/sample — 1296 for 16p, 1620 for 20p),
/// `policies.bin` (140 f32/sample), `values.bin` (1 f32/sample), `players.bin`
/// (1 u8/sample), `manifest.json`. `metas` describes the per-game segmentation
/// for the manifest. The state stride is taken from the samples themselves and
/// MUST be uniform (asserted) — the run's plane count is a run-level property.
/// Returns the sample count written.
///
/// Legacy seam: delegates to [`write_samples_stamped`] with NO label stamp —
/// byte-identical manifests for every existing caller. New shard producers
/// (the farm generator) should stamp.
pub fn write_samples(
    dir: &Path,
    prefix: &str,
    samples: &[Sample],
    metas: &[GameMeta],
) -> std::io::Result<usize> {
    write_samples_stamped(dir, prefix, samples, metas, None)
}

/// [`write_samples`] + an optional [`LabelConvention`] stamp in the manifest
/// (data_audit S3). `None` = byte-identical legacy manifest.
pub fn write_samples_stamped(
    dir: &Path,
    prefix: &str,
    samples: &[Sample],
    metas: &[GameMeta],
    convention: Option<&LabelConvention>,
) -> std::io::Result<usize> {
    std::fs::create_dir_all(dir)?;

    // The shard's tensor stride, from the data itself (default 16p when empty).
    let tensor_len = samples.first().map(|s| s.state.len()).unwrap_or(TENSOR_LEN);
    assert!(
        tensor_len == TENSOR_LEN || tensor_len == TENSOR_LEN20,
        "write_samples: unsupported tensor len {tensor_len} (want {TENSOR_LEN} or {TENSOR_LEN20})"
    );

    // states.bin — tensor_len f32 LE per sample, C-contiguous.
    let mut sw = BufWriter::new(File::create(dir.join(format!("{prefix}_states.bin")))?);
    for s in samples {
        assert_eq!(
            s.state.len(),
            tensor_len,
            "write_samples: mixed plane counts in one shard (run-level property violated)"
        );
        for v in s.state.iter() {
            sw.write_all(&v.to_le_bytes())?;
        }
    }
    sw.flush()?;

    // policies.bin — 140 f32 LE per sample.
    let mut pw = BufWriter::new(File::create(dir.join(format!("{prefix}_policies.bin")))?);
    for s in samples {
        for v in s.policy.iter() {
            pw.write_all(&v.to_le_bytes())?;
        }
    }
    pw.flush()?;

    // values.bin — 1 f32 LE per sample.
    let mut vw = BufWriter::new(File::create(dir.join(format!("{prefix}_values.bin")))?);
    for s in samples {
        vw.write_all(&s.value.to_le_bytes())?;
    }
    vw.flush()?;

    // players.bin — 1 u8 per sample.
    let mut plw = BufWriter::new(File::create(dir.join(format!("{prefix}_players.bin")))?);
    for s in samples {
        plw.write_all(&[s.player])?;
    }
    plw.flush()?;

    // aux.bin — 2 f32 LE per sample (moves-left, final race differential).
    let mut aw = BufWriter::new(File::create(dir.join(format!("{prefix}_aux.bin")))?);
    for s in samples {
        for v in s.aux.iter() {
            aw.write_all(&v.to_le_bytes())?;
        }
    }
    aw.flush()?;

    // manifest.json — hand-formatted (no serde).
    let games_json: Vec<String> = metas
        .iter()
        .map(|m| {
            let (result_str, extra) = match m.result {
                GameResult::Win(w) => ("win", format!("\"winner\": {w}")),
                GameResult::CapDraw => ("cap_draw", "\"winner\": null".to_string()),
                GameResult::CapGoalDistance { score_p0 } => {
                    ("cap_goal_distance", format!("\"score_p0\": {score_p0}"))
                }
            };
            format!(
                "    {{\"start_index\": {}, \"n_moves\": {}, \"result\": \"{}\", {}}}",
                m.start_index, m.n_moves, result_str, extra
            )
        })
        .collect();

    // Optional label-convention stamp (data_audit S3): its own top-level key,
    // emitted ONLY when provided so legacy manifests stay byte-identical.
    let stamp = match convention {
        Some(c) => format!("\"label_convention\": {},\n", c.to_json()),
        None => String::new(),
    };
    let manifest = format!(
        "{{\n\
         \"format\": \"quoridor-selfplay-v2\",\n\
         \"endian\": \"little\",\n\
         \"dtype\": \"float32\",\n\
         \"order\": \"C\",\n\
         \"n_samples\": {n},\n\
         \"n_games\": {ng},\n\
         \"tensor_len\": {tl},\n\
         \"state_shape\": [{pl}, 9, 9],\n\
         \"n_actions\": {ac},\n\
         {stamp}\
         \"value_sign\": \"sample.value is from that sample's own player's \
perspective (+1 win, -1 loss, 0 draw, +/-score for a goal-distance cap); zero-sum\",\n\
         \"files\": {{\"states\": \"{prefix}_states.bin\", \"policies\": \
\"{prefix}_policies.bin\", \"values\": \"{prefix}_values.bin\", \"players\": \
\"{prefix}_players.bin\"}},\n\
         \"games\": [\n{games}\n  ]\n\
         }}\n",
        n = samples.len(),
        ng = metas.len(),
        tl = tensor_len,
        pl = tensor_len / PLANE_SIZE,
        ac = ACTION_COUNT,
        stamp = stamp,
        prefix = prefix,
        games = games_json.join(",\n"),
    );
    File::create(dir.join(format!("{prefix}_manifest.json")))
        .and_then(|mut f| f.write_all(manifest.as_bytes()))?;

    Ok(samples.len())
}

/// Read the [`LabelConvention`] stamp back out of `<prefix>_manifest.json`.
///
/// TOLERANT BY CONTRACT: `None` for a missing manifest, a legacy manifest
/// without the stamp, or a stamp any field of which fails to parse — the
/// reader must accept every shard ever written (enforcement/quarantine is the
/// R1 cert slot, not this function). House-style substring parse, no serde,
/// mirroring the book loader.
pub fn read_label_convention(dir: &Path, prefix: &str) -> Option<LabelConvention> {
    let text = std::fs::read_to_string(dir.join(format!("{prefix}_manifest.json"))).ok()?;
    let ki = text.find("\"label_convention\"")?;
    let ob = ki + text[ki..].find('{')?;
    let cb = ob + text[ob..].find('}')?; // stamp object has no nested braces
    let obj = &text[ob + 1..cb];
    // Value of `key` inside the flat stamp object, trimmed, quotes kept.
    let field = |key: &str| -> Option<&str> {
        let tag = format!("\"{key}\"");
        let i = obj.find(&tag)? + tag.len();
        let rest = obj[i..].trim_start().strip_prefix(':')?.trim_start();
        let end = rest.find(',').unwrap_or(rest.len());
        Some(rest[..end].trim())
    };
    Some(LabelConvention {
        gamma: field("gamma")?.parse().ok()?,
        q_mix: field("q_mix")?.parse().ok()?,
        forced_k: field("forced_k")?.parse().ok()?,
        exact_labels: field("exact_labels")?.parse().ok()?,
        planes: field("planes")?.parse().ok()?,
        n_sims: field("n_sims")?.parse().ok()?,
        resign_threshold: field("resign_threshold")?.parse().ok()?,
        playout_fraction: field("playout_fraction")?.parse().ok()?,
        // BACKWARD COMPAT: absent on every pre-completed-Q stamp — those
        // shards were all visit-count targets, so default (never fail) to
        // "visits" rather than rejecting the whole stamp.
        policy_target: field("policy_target")
            .map(|s| s.trim_matches('"').to_string())
            .unwrap_or_else(|| "visits".to_string()),
        // BACKWARD COMPAT: absent on every pre-MCGS stamp — those shards
        // were all tree-search targets, so default (never fail) to "tree"
        // rather than rejecting the whole stamp.
        search_driver: field("search_driver")
            .map(|s| s.trim_matches('"').to_string())
            .unwrap_or_else(|| "tree".to_string()),
        git_sha: field("git_sha")?.trim_matches('"').to_string(),
    })
}

/// Inverse of [`write_samples`]: read the four blobs back into `Vec<Sample>`. The
/// sample count is inferred from `values.bin` length / 4 (one f32 per sample), so
/// no manifest parse is needed. Values come back bit-exact (LE round-trip).
///
/// PLANES DETECTION: the shard format has no header, so the state stride is
/// inferred from record-size divisibility against the known sample count —
/// `states.bin` must be EXACTLY `n * 1620 * 4` bytes (20-plane) or
/// `n * 1296 * 4` bytes (16-plane); 1620 is probed first (the `reencode20`
/// reconstruction convention). Anything else errors loudly (`InvalidData`)
/// rather than truncating: a torn shard must be retried, never half-read.
///
/// EVERY blob is length-checked BEFORE any slicing (data_audit finding 10):
/// a short `policies`/`players`/`aux` blob used to panic the caller (fatal
/// under `panic = "abort"` — it killed the trainer's in-RAM window), and an
/// all-empty shard used to ingest silently as `Ok(0)`. Both are `Err` now, so
/// the ingest quarantine path handles all five blobs uniformly.
pub fn read_samples(dir: &Path, prefix: &str) -> std::io::Result<Vec<Sample>> {
    let read_blob = |suffix: &str| -> std::io::Result<Vec<u8>> {
        std::fs::read(dir.join(format!("{prefix}_{suffix}")))
    };
    let torn = |msg: String| std::io::Error::new(std::io::ErrorKind::InvalidData, msg);
    let values_b = read_blob("values.bin")?;
    let states_b = read_blob("states.bin")?;
    let policies_b = read_blob("policies.bin")?;
    let players_b = read_blob("players.bin")?;
    let aux_b = read_blob("aux.bin")?; // v2 format: hard requirement (catches stale generators)

    if values_b.is_empty() || values_b.len() % 4 != 0 {
        return Err(torn(format!(
            "{}/{prefix}_values.bin: {} bytes — empty or torn (want a positive multiple of 4)",
            dir.display(),
            values_b.len()
        )));
    }
    let n = values_b.len() / 4;
    let tensor_len = if states_b.len() == n * TENSOR_LEN20 * 4 {
        TENSOR_LEN20
    } else if states_b.len() == n * TENSOR_LEN * 4 {
        TENSOR_LEN
    } else {
        return Err(torn(format!(
            "{}/{prefix}_states.bin: {} bytes is neither {n}x{TENSOR_LEN}x4 (16p) nor \
             {n}x{TENSOR_LEN20}x4 (20p) — torn or foreign shard",
            dir.display(),
            states_b.len()
        )));
    };
    if policies_b.len() != n * ACTION_COUNT * 4 {
        return Err(torn(format!(
            "{}/{prefix}_policies.bin: {} bytes != {n}x{ACTION_COUNT}x4 — torn shard",
            dir.display(),
            policies_b.len()
        )));
    }
    if players_b.len() != n {
        return Err(torn(format!(
            "{}/{prefix}_players.bin: {} bytes != {n} — torn shard",
            dir.display(),
            players_b.len()
        )));
    }
    if aux_b.len() != n * 2 * 4 {
        return Err(torn(format!(
            "{}/{prefix}_aux.bin: {} bytes != {n}x2x4 — torn shard",
            dir.display(),
            aux_b.len()
        )));
    }
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let mut state = vec![0.0f32; tensor_len].into_boxed_slice();
        for (j, slot) in state.iter_mut().enumerate() {
            let off = (i * tensor_len + j) * 4;
            *slot = f32::from_le_bytes(states_b[off..off + 4].try_into().unwrap());
        }
        let mut policy = [0.0f32; ACTION_COUNT];
        for (j, slot) in policy.iter_mut().enumerate() {
            let off = (i * ACTION_COUNT + j) * 4;
            *slot = f32::from_le_bytes(policies_b[off..off + 4].try_into().unwrap());
        }
        let value = f32::from_le_bytes(values_b[i * 4..i * 4 + 4].try_into().unwrap());
        let player = players_b[i];
        let mut aux = [0.0f32; 2];
        for (j, slot) in aux.iter_mut().enumerate() {
            let off = (i * 2 + j) * 4;
            *slot = f32::from_le_bytes(aux_b[off..off + 4].try_into().unwrap());
        }
        out.push(Sample {
            state,
            policy,
            player,
            value,
            aux,
        });
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn blank(player: u8) -> Sample {
        Sample {
            state: vec![0.0f32; TENSOR_LEN].into_boxed_slice(),
            policy: [0.0f32; ACTION_COUNT],
            player,
            value: 0.0,
            aux: [0.0; 2],
        }
    }

    // --- 1. assign_values: own-perspective, zero-sum --------------------- //
    #[test]
    fn assign_values_signs() {
        let players = [0u8, 1, 0];
        let vals = |result: GameResult| {
            let mut s: Vec<Sample> = players.iter().map(|&p| blank(p)).collect();
            assign_values(&mut s, result);
            s.iter().map(|x| x.value).collect::<Vec<f32>>()
        };
        assert_eq!(vals(GameResult::Win(0)), vec![1.0, -1.0, 1.0]);
        assert_eq!(vals(GameResult::Win(1)), vec![-1.0, 1.0, -1.0]);
        assert_eq!(vals(GameResult::CapDraw), vec![0.0, 0.0, 0.0]);
        assert_eq!(
            vals(GameResult::CapGoalDistance { score_p0: 0.5 }),
            vec![0.5, -0.5, 0.5]
        );
    }

    // --- 1b. discounted variant: win-faster gradient ---------------------- //
    /// gamma=1.0 must be BIT-identical to assign_values (the off-switch); at
    /// gamma<1 decisive targets scale by gamma^(T-1-i) — the final searched
    /// position keeps its full ±1, earlier positions decay in magnitude with the
    /// sign preserved — and cap outcomes are untouched.
    #[test]
    fn assign_values_discount() {
        let players = [0u8, 1, 0, 1];
        let build = || players.iter().map(|&p| blank(p)).collect::<Vec<Sample>>();

        // Off-switch: gamma = 1.0 (and >1, and NaN) == classic assignment.
        for g in [1.0f32, 1.5, f32::NAN] {
            let mut a = build();
            assign_values_discounted(&mut a, GameResult::Win(0), g);
            let mut b = build();
            assign_values(&mut b, GameResult::Win(0));
            for (x, y) in a.iter().zip(b.iter()) {
                assert_eq!(x.value.to_bits(), y.value.to_bits(), "gamma={g} must be exact");
            }
        }

        // gamma = 0.9, T = 4, winner P1: value_i = z_i * 0.9^(3-i).
        let mut s = build();
        assign_values_discounted(&mut s, GameResult::Win(1), 0.9);
        let g = 0.9f32;
        let expect = [-(g * g * g), g * g, -g, 1.0f32];
        for (i, (smp, e)) in s.iter().zip(expect.iter()).enumerate() {
            assert!((smp.value - e).abs() < 1e-6, "i={i}: {} != {e}", smp.value);
        }
        // Monotone magnitude ramp toward the end (the actual gradient).
        for w in s.windows(2) {
            assert!(w[1].value.abs() > w[0].value.abs());
        }

        // Cap outcomes are NOT discounted.
        let mut c = build();
        assign_values_discounted(&mut c, GameResult::CapGoalDistance { score_p0: 0.5 }, 0.9);
        assert_eq!(
            c.iter().map(|x| x.value).collect::<Vec<f32>>(),
            vec![0.5, -0.5, 0.5, -0.5]
        );
    }

    // --- 2. goal_distance: empty board + one detour wall ----------------- //
    #[test]
    fn goal_distance_basic_and_wall() {
        let s = GameState::start();
        // P0 at cell 4 (row0,col4) -> ROW8 is 8 straight souths; P1 at 76 -> ROW0 is 8.
        assert_eq!(goal_distance(s.pawn[0], GOAL[0], s.hblock, s.vblock), Some(8));
        assert_eq!(goal_distance(s.pawn[1], GOAL[1], s.hblock, s.vblock), Some(8));

        // A horizontal wall at slot (0,4) severs the south edges of cells (0,4)
        // and (0,5), so P0's straight descent is blocked and it must sidestep one
        // column: the shortest path grows by exactly one step (8 -> 9).
        let mut w = GameState::start();
        w.setup_wall(crate::slot(0, 4) as usize, true);
        assert_eq!(
            goal_distance(w.pawn[0], GOAL[0], w.hblock, w.vblock),
            Some(9),
            "one wall in front of P0 should add exactly one detour step"
        );
    }

    // --- 4. planes-aware recording + shard round-trip -------------------- //

    /// A searched-looking sample at the given plane count: uniform policy over
    /// the legal set, tagged value/aux, real encoded state.
    fn sample_at(s: &GameState, planes: usize, tag: f32) -> Sample {
        let mask = crate::legal_mask(s);
        let n = mask.iter().filter(|&&b| b).count().max(1);
        let p = 1.0 / n as f32;
        let pairs: Vec<(usize, f32)> =
            (0..ACTION_COUNT).filter(|&a| mask[a]).map(|a| (a, p)).collect();
        let mut smp = Sample::record_planes(s, &pairs, planes);
        smp.value = tag;
        smp.aux = [tag * 0.5, -tag * 0.25];
        smp
    }

    /// record_planes(16) must be byte-identical to the legacy record();
    /// record_planes(20) must match encode20 exactly.
    #[test]
    fn record_planes_matches_encoders() {
        let mut rng = crate::Rng::new(0x20AD);
        for _ in 0..40 {
            let plies = rng.below(50);
            let s = crate::random_state(&mut rng, plies);
            let r16 = Sample::record(&s, &[]);
            let rp16 = Sample::record_planes(&s, &[], PLANES);
            assert_eq!(r16.state.len(), TENSOR_LEN);
            assert!(r16.state.iter().zip(rp16.state.iter()).all(|(a, b)| a.to_bits() == b.to_bits()));
            assert!(r16.state.iter().zip(crate::encode(&s).iter()).all(|(a, b)| a.to_bits() == b.to_bits()));
            let rp20 = Sample::record_planes(&s, &[], PLANES20);
            assert_eq!(rp20.planes(), 20);
            assert!(rp20
                .state
                .iter()
                .zip(crate::encode20(&s).iter())
                .all(|(a, b)| a.to_bits() == b.to_bits()));
        }
    }

    /// LabelConvention stamp (data_audit S3): round-trips through the manifest
    /// field-exact (floats via the shortest round-trip repr), a shard written
    /// WITHOUT a stamp reads back `None` (legacy tolerance — the reader must
    /// accept every shard ever written), a malformed stamp degrades to `None`
    /// rather than erroring, and stamping leaves the blob round-trip intact.
    #[test]
    fn label_convention_stamp_round_trips_and_tolerates_absence() {
        let mut rng = crate::Rng::new(0x57A3);
        let s = crate::random_state(&mut rng, 12);
        let samples = vec![sample_at(&s, 20, 0.5)];
        let metas =
            [GameMeta { start_index: 0, n_moves: 1, result: GameResult::Win(0) }];
        let conv = LabelConvention {
            gamma: 0.995,
            q_mix: 0.25,
            forced_k: 2.0,
            exact_labels: true,
            planes: 20,
            n_sims: 3000,
            resign_threshold: -0.9,
            playout_fraction: 0.3,
            policy_target: "completed_q".to_string(),
            search_driver: "mcgs".to_string(),
            git_sha: "abc123def456".to_string(),
        };
        let dir = std::env::temp_dir().join(format!("quoridor_stamp_{}", std::process::id()));

        // Stamped: round-trips exactly; blobs unaffected.
        let n = write_samples_stamped(&dir, "selfplay", &samples, &metas, Some(&conv))
            .expect("write stamped shard");
        assert_eq!(n, 1);
        let back = read_label_convention(&dir, "selfplay").expect("stamp present");
        assert_eq!(back, conv, "stamp must round-trip field-exact");
        assert_eq!(read_samples(&dir, "selfplay").expect("blobs intact").len(), 1);

        // LEGACY STAMP (pre-completed-Q): a manifest whose stamp LACKS the
        // policy_target field must still parse, defaulting to "visits" — the
        // reader accepts every shard ever written. Simulate by stripping the
        // field from the just-written manifest.
        let mpath = dir.join("selfplay_manifest.json");
        let text = std::fs::read_to_string(&mpath).expect("read manifest");
        let stripped = text.replace("\"policy_target\": \"completed_q\", ", "");
        assert_ne!(text, stripped, "strip must remove the written field");
        std::fs::write(&mpath, &stripped).expect("write legacy-stamp manifest");
        let legacy = read_label_convention(&dir, "selfplay")
            .expect("legacy stamp without policy_target must still parse");
        assert_eq!(legacy.policy_target, "visits", "missing field defaults to visits");
        let mut expect = conv.clone();
        expect.policy_target = "visits".to_string();
        assert_eq!(legacy, expect, "every OTHER field must survive the legacy parse");

        // LEGACY STAMP (pre-MCGS): the same contract for search_driver — a
        // stamp lacking the field must parse, defaulting to "tree".
        let stripped2 = stripped.replace("\"search_driver\": \"mcgs\", ", "");
        assert_ne!(stripped, stripped2, "strip must remove the written field");
        std::fs::write(&mpath, &stripped2).expect("write pre-mcgs-stamp manifest");
        let legacy2 = read_label_convention(&dir, "selfplay")
            .expect("legacy stamp without search_driver must still parse");
        assert_eq!(legacy2.search_driver, "tree", "missing field defaults to tree");
        let mut expect2 = expect.clone();
        expect2.search_driver = "tree".to_string();
        assert_eq!(legacy2, expect2, "every OTHER field must survive the legacy parse");

        // Legacy (unstamped): reader tolerates absence — `None`, no error.
        write_samples(&dir, "selfplay", &samples, &metas).expect("write legacy shard");
        assert_eq!(read_label_convention(&dir, "selfplay"), None, "legacy shard => None");
        // Missing manifest entirely => None.
        std::fs::remove_file(dir.join("selfplay_manifest.json")).expect("rm manifest");
        assert_eq!(read_label_convention(&dir, "selfplay"), None, "no manifest => None");
        // Malformed stamp (unparseable field) degrades to None, never panics.
        std::fs::write(
            dir.join("selfplay_manifest.json"),
            "{\"label_convention\": {\"gamma\": \"soup\"}}",
        )
        .expect("write malformed");
        assert_eq!(read_label_convention(&dir, "selfplay"), None, "malformed => None");

        let _ = std::fs::remove_dir_all(&dir);
    }

    /// FOCUSED ROUND-TRIP (deploy blocker test): record N samples at planes=20
    /// through the Sample/shard writer, read back, byte-identical — and the
    /// reader must auto-detect the 20-plane stride with no manifest.
    #[test]
    fn shard_roundtrip_20p_byte_identical() {
        let mut rng = crate::Rng::new(0x20F1);
        let states: Vec<GameState> = (0..24)
            .map(|_| {
                let plies = rng.below(40);
                crate::random_state(&mut rng, plies)
            })
            .collect();
        let samples: Vec<Sample> = states
            .iter()
            .enumerate()
            .map(|(i, s)| sample_at(s, 20, (i as f32 - 12.0) / 12.0))
            .collect();
        let metas = [GameMeta { start_index: 0, n_moves: samples.len(), result: GameResult::Win(0) }];
        let dir = std::env::temp_dir().join(format!("quoridor_rt20_{}", std::process::id()));
        let n = write_samples(&dir, "selfplay", &samples, &metas).expect("write 20p shard");
        assert_eq!(n, samples.len());
        let back = read_samples(&dir, "selfplay").expect("read 20p shard");
        let _ = std::fs::remove_dir_all(&dir);
        assert_eq!(back.len(), samples.len());
        for (o, b) in samples.iter().zip(&back) {
            assert_eq!(b.state.len(), TENSOR_LEN20, "reader must detect the 20p stride");
            assert!(o.state.iter().zip(b.state.iter()).all(|(x, y)| x.to_bits() == y.to_bits()));
            assert!(o.policy.iter().zip(b.policy.iter()).all(|(x, y)| x.to_bits() == y.to_bits()));
            assert_eq!(o.value.to_bits(), b.value.to_bits());
            assert_eq!(o.player, b.player);
            assert_eq!(o.aux[0].to_bits(), b.aux[0].to_bits());
            assert_eq!(o.aux[1].to_bits(), b.aux[1].to_bits());
        }
    }

    /// INGEST-CONVERSION test: write a 16p shard, run the conversion path
    /// (read + samples_to_planes20), and verify the 20p output re-encodes to
    /// exactly encode20 of the reconstructed states — with zero drops on clean
    /// data and all targets carried through verbatim.
    #[test]
    fn ingest_conversion_16p_shard_to_20p() {
        let mut rng = crate::Rng::new(0x16_20);
        let states: Vec<GameState> = (0..24)
            .map(|_| {
                let plies = rng.below(40);
                crate::random_state(&mut rng, plies)
            })
            .collect();
        let samples: Vec<Sample> = states
            .iter()
            .enumerate()
            .map(|(i, s)| sample_at(s, 16, i as f32 / 24.0))
            .collect();
        let metas = [GameMeta { start_index: 0, n_moves: samples.len(), result: GameResult::Win(1) }];
        let dir = std::env::temp_dir().join(format!("quoridor_ing16_{}", std::process::id()));
        write_samples(&dir, "selfplay", &samples, &metas).expect("write 16p shard");
        let back = read_samples(&dir, "selfplay").expect("read 16p shard");
        let _ = std::fs::remove_dir_all(&dir);
        assert!(back.iter().all(|s| s.state.len() == TENSOR_LEN));

        let (conv, dropped) = samples_to_planes20(back);
        assert_eq!(dropped, 0, "clean self-recorded data must convert without drops");
        assert_eq!(conv.len(), states.len());
        for ((c, s), o) in conv.iter().zip(&states).zip(&samples) {
            // The converted tensor IS encode20 of the reconstructed state — and
            // the reconstruction is validated bit-exact inside to_planes20, so
            // comparing against encode20(original state) closes the loop.
            let e20 = crate::encode20(s);
            assert_eq!(c.state.len(), TENSOR_LEN20);
            assert!(c.state.iter().zip(e20.iter()).all(|(x, y)| x.to_bits() == y.to_bits()));
            // Targets carry through verbatim.
            assert!(o.policy.iter().zip(c.policy.iter()).all(|(x, y)| x.to_bits() == y.to_bits()));
            assert_eq!(o.value.to_bits(), c.value.to_bits());
            assert_eq!(o.player, c.player);
        }

        // Already-20p samples pass through samples_to_planes20 untouched.
        let twenty: Vec<Sample> = states.iter().map(|s| sample_at(s, 20, 0.5)).collect();
        let (through, d2) = samples_to_planes20(twenty.clone());
        assert_eq!(d2, 0);
        for (a, b) in twenty.iter().zip(&through) {
            assert!(a.state.iter().zip(b.state.iter()).all(|(x, y)| x.to_bits() == y.to_bits()));
        }
    }

    /// SHORT-READ GUARDS (data_audit finding 10): a shard with ANY of its five
    /// blobs truncated — by one byte or to empty — must come back `Err`, never
    /// panic (under `panic = "abort"` a slice OOB killed the whole trainer and
    /// its in-RAM window) and never a silent `Ok`. An all-empty shard (the
    /// `Ok(0 samples)` hole) must also be `Err`.
    #[test]
    fn read_samples_rejects_truncated_and_empty_blobs() {
        use std::fs::OpenOptions;

        let blobs = [
            "selfplay_states.bin",
            "selfplay_policies.bin",
            "selfplay_values.bin",
            "selfplay_players.bin",
            "selfplay_aux.bin",
        ];
        let write_shard = |tag: &str| -> std::path::PathBuf {
            let mut rng = crate::Rng::new(0x7042);
            let states: Vec<GameState> = (0..8)
                .map(|_| {
                    let plies = rng.below(30);
                    crate::random_state(&mut rng, plies)
                })
                .collect();
            let samples: Vec<Sample> =
                states.iter().enumerate().map(|(i, s)| sample_at(s, 16, i as f32 / 8.0)).collect();
            let metas =
                [GameMeta { start_index: 0, n_moves: samples.len(), result: GameResult::Win(0) }];
            let dir = std::env::temp_dir()
                .join(format!("quoridor_trunc_{}_{tag}", std::process::id()));
            let _ = std::fs::remove_dir_all(&dir);
            write_samples(&dir, "selfplay", &samples, &metas).expect("write shard");
            dir
        };

        // Sanity: the untouched shard reads back fine.
        let dir = write_shard("ok");
        assert!(read_samples(&dir, "selfplay").is_ok());
        let _ = std::fs::remove_dir_all(&dir);

        for blob in blobs {
            // Truncate by ONE byte -> Err (was: index-OOB panic on
            // policies/players/aux; only states/values errored).
            let dir = write_shard("t1");
            let p = dir.join(blob);
            let len = std::fs::metadata(&p).expect("blob exists").len();
            OpenOptions::new()
                .write(true)
                .open(&p)
                .and_then(|f| f.set_len(len - 1))
                .expect("truncate");
            assert!(
                read_samples(&dir, "selfplay").is_err(),
                "{blob} short by 1 byte must be Err"
            );
            let _ = std::fs::remove_dir_all(&dir);

            // Truncate to EMPTY -> Err.
            let dir = write_shard("t0");
            let p = dir.join(blob);
            OpenOptions::new()
                .write(true)
                .open(&p)
                .and_then(|f| f.set_len(0))
                .expect("truncate to empty");
            assert!(read_samples(&dir, "selfplay").is_err(), "empty {blob} must be Err");
            let _ = std::fs::remove_dir_all(&dir);
        }

        // ALL blobs empty (a 0-sample shard) -> Err, not Ok(0).
        let dir = write_shard("all0");
        for blob in blobs {
            OpenOptions::new()
                .write(true)
                .open(dir.join(blob))
                .and_then(|f| f.set_len(0))
                .expect("truncate all");
        }
        assert!(
            read_samples(&dir, "selfplay").is_err(),
            "an all-empty shard must be Err, not Ok(0 samples)"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    // --- 3. cap_goal_distance_score: sign + symmetry --------------------- //
    #[test]
    fn cap_score_sign_and_symmetry() {
        // P0 one step from goal (cell 67 -> d0 = 1); P1 at home (cell 76 -> d1 = 8).
        let favored = GameState::with_pawns(67, 76, 0);
        let sc = cap_goal_distance_score(&favored);
        assert!(sc > 0.0, "P0 much closer to its goal must score > 0, got {sc}");
        assert!((sc - (8.0 - 1.0) / CAP_DIST_SCALE).abs() < 1e-6);

        // Mirror-symmetric start: both pawns 8 from goal => score ~ 0.
        let sym = GameState::with_pawns(4, 76, 0);
        assert!(
            cap_goal_distance_score(&sym).abs() < 1e-6,
            "symmetric start must score ~0"
        );
    }
}
