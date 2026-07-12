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
use crate::{encode_into, GameState, ACTION_COUNT, GOAL, TENSOR_LEN};

use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;

/// One self-play training example: a searched position plus its policy/value
/// targets. Shapes are type-enforced by the [`TENSOR_LEN`]/[`ACTION_COUNT`] consts.
#[derive(Clone)]
pub struct Sample {
    /// Canonical CHW encoded state (side-to-move perspective), length [`TENSOR_LEN`].
    pub state: [f32; TENSOR_LEN],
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
    /// Record a searched position: encode `state`, scatter the (action, prob)
    /// `policy_pairs` into a zeroed policy vector, copy the side to move. `value`
    /// is a placeholder `0.0`, set later by [`assign_values`].
    pub fn record(state: &GameState, policy_pairs: &[(usize, f32)]) -> Sample {
        let mut s = [0.0f32; TENSOR_LEN];
        encode_into(state, &mut s);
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

/// Serialize `samples` to `dir` as four flat little-endian blobs plus a JSON
/// manifest, mirroring the `gen_states` house style (raw `to_le_bytes`, hand-
/// formatted manifest, no serde). Files written (under `<prefix>_`):
/// `states.bin` (567 f32/sample), `policies.bin` (140 f32/sample), `values.bin`
/// (1 f32/sample), `players.bin` (1 u8/sample), `manifest.json`. `metas` describes
/// the per-game segmentation for the manifest. Returns the sample count written.
pub fn write_samples(
    dir: &Path,
    prefix: &str,
    samples: &[Sample],
    metas: &[GameMeta],
) -> std::io::Result<usize> {
    std::fs::create_dir_all(dir)?;

    // states.bin — 567 f32 LE per sample, C-contiguous.
    let mut sw = BufWriter::new(File::create(dir.join(format!("{prefix}_states.bin")))?);
    for s in samples {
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
         \"value_sign\": \"sample.value is from that sample's own player's \
perspective (+1 win, -1 loss, 0 draw, +/-score for a goal-distance cap); zero-sum\",\n\
         \"files\": {{\"states\": \"{prefix}_states.bin\", \"policies\": \
\"{prefix}_policies.bin\", \"values\": \"{prefix}_values.bin\", \"players\": \
\"{prefix}_players.bin\"}},\n\
         \"games\": [\n{games}\n  ]\n\
         }}\n",
        n = samples.len(),
        ng = metas.len(),
        tl = TENSOR_LEN,
        pl = crate::PLANES,
        ac = ACTION_COUNT,
        prefix = prefix,
        games = games_json.join(",\n"),
    );
    File::create(dir.join(format!("{prefix}_manifest.json")))
        .and_then(|mut f| f.write_all(manifest.as_bytes()))?;

    Ok(samples.len())
}

/// Inverse of [`write_samples`]: read the four blobs back into `Vec<Sample>`. The
/// sample count is inferred from `values.bin` length / 4 (one f32 per sample), so
/// no manifest parse is needed. Values come back bit-exact (LE round-trip).
pub fn read_samples(dir: &Path, prefix: &str) -> std::io::Result<Vec<Sample>> {
    let read_blob = |suffix: &str| -> std::io::Result<Vec<u8>> {
        std::fs::read(dir.join(format!("{prefix}_{suffix}")))
    };
    let values_b = read_blob("values.bin")?;
    let states_b = read_blob("states.bin")?;
    let policies_b = read_blob("policies.bin")?;
    let players_b = read_blob("players.bin")?;
    let aux_b = read_blob("aux.bin")?; // v2 format: hard requirement (catches stale generators)

    let n = values_b.len() / 4;
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let mut state = [0.0f32; TENSOR_LEN];
        for (j, slot) in state.iter_mut().enumerate() {
            let off = (i * TENSOR_LEN + j) * 4;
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
            state: [0.0f32; TENSOR_LEN],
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
