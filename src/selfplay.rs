//! Phase 3.3 — self-play augmentations (pure math + config, std-only).
//!
//! This module holds the three AlphaZero self-play mechanisms that turn a raw
//! MCTS search into a *training-data generator*: root Dirichlet noise (forces
//! exploration of root alternatives the policy net is over-confident about),
//! temperature sampling of the played move from the visit counts (decorrelates
//! self-play games early, then sharpens to argmax for accurate late play), and
//! a resignation predicate (lets clearly-lost games stop early without poisoning
//! the value target — calibrated against a held-out fraction of games).
//!
//! ## Why a SEPARATE, mcts-FREE module
//! Everything here is **pure numeric math over primitive slices/scalars**: it
//! imports ONLY [`crate::Rng`] and `std::f64::consts::PI`, and NEVER references a
//! single `mcts` type. That one-way dependency direction is load-bearing — it
//! lets `mcts.rs` depend on `selfplay` (for the Dirichlet sampler + [`RootNoise`])
//! WITHOUT creating a module cycle. The ergonomic glue that touches a tree
//! (`SearchResult::sample_action` / `should_resign` / `root_value_side_to_move`)
//! lives in `mcts.rs` and delegates DOWN to the free functions here.
//!
//! ## Determinism
//! Every randomized routine takes `&mut Rng` LAST and is fully deterministic for a
//! fixed seed (same seed -> byte-exact sequence — the property the acceptance tests
//! pin and that self-play replay depends on). Most routines consume a *fixed*
//! number of draws per call (documented per-fn); the one exception is the
//! Marsaglia-Tsang gamma rejection sampler behind [`sample_dirichlet`], whose
//! accept/reject loop consumes a data-dependent — but seed-deterministic — number
//! of draws. Byte-exact reproduction follows from determinism (same seed -> same
//! accept/reject sequence), NOT from a fixed draw count.
//!
//! ## std-only / ALWAYS compiled
//! This is a `pub mod`, NOT `cfg(feature = "nn")`: it carries zero external deps
//! and must build + unit-test under plain `cargo test` with no libtorch. It is
//! the library module `quoridor::selfplay`, distinct from the `src/bin/selfplay.rs`
//! binary (a different crate target, gated on `nn`) — no collision.

use crate::Rng;
use std::f64::consts::PI;

/// Temperature at/below which sampling collapses to a deterministic argmax over
/// the visit counts (lowest-index tie-break), bit-matching
/// `SearchResult::best_action`.
///
/// WHY a hard floor rather than letting `tau -> 0` do it numerically: at a tiny
/// but nonzero `tau` the weights `N^(1/tau)` are astronomically peaked but still
/// *finite and distinct*, so the cumulative sampler would (almost always, yet not
/// provably-always) pick the max. Snapping to argmax below this epsilon makes the
/// "deterministic late play" guarantee EXACT — and the argmax branch draws no rng
/// at all, so it composes cleanly with replay. Chosen at `1e-6` so the default
/// schedule's `tau_final = 1e-3` stays firmly in the *stochastic* (sampled)
/// regime while still being effectively argmax in practice (see `tau()` doc).
pub const TAU_ARGMAX_EPS: f64 = 1e-6;

/// Symmetric Dirichlet root-noise parameters (AlphaZero's exploration prior).
///
/// `alpha` is the (shared) concentration of every category of the symmetric
/// `Dir(alpha)` over the root's legal children; `epsilon` is the mixing weight.
/// The blended prior is `(1 - epsilon) * P + epsilon * eta`, so `epsilon = 0`
/// recovers the raw policy exactly and `epsilon = 1` replaces it with pure noise.
/// Defaults `alpha = 0.3, epsilon = 0.25` are AZ-chess-scale values (`alpha`
/// scales inversely with branching; 0.3 suits Quoridor's ~10-130 root moves).
#[derive(Clone, Copy, Debug)]
pub struct RootNoise {
    /// Shared concentration of the symmetric Dirichlet. Must be finite and > 0.
    pub alpha: f32,
    /// Mixing weight in `[0, 1]`. 0 = raw policy, 1 = pure noise.
    pub epsilon: f32,
}

impl Default for RootNoise {
    fn default() -> Self {
        RootNoise {
            alpha: 0.3,
            epsilon: 0.25,
        }
    }
}

/// Move-sampling temperature schedule: hot (`tau_init`) for the opening, then a
/// hard switch to cold (`tau_final`) after `cutoff_moves` plies.
///
/// WHY a step schedule (not a smooth decay): it is the original AZ recipe and is
/// trivially reproducible and configurable. Hot early play (`tau = 1`, sample
/// proportional to visits) injects opening diversity into the self-play set; cold
/// late play (`tau_final` effectively argmax) keeps endgames accurate so the
/// value target is not corrupted by deliberately-suboptimal late moves.
#[derive(Clone, Copy, Debug)]
pub struct TemperatureSchedule {
    /// Temperature for plies `< cutoff_moves` (default 1.0 == raw visit policy).
    pub tau_init: f64,
    /// Temperature for plies `>= cutoff_moves` (default 1e-3 == ~argmax).
    pub tau_final: f64,
    /// Ply at which the schedule switches from `tau_init` to `tau_final`.
    pub cutoff_moves: u32,
}

impl Default for TemperatureSchedule {
    fn default() -> Self {
        TemperatureSchedule {
            tau_init: 1.0,
            tau_final: 1e-3,
            cutoff_moves: 30,
        }
    }
}

impl TemperatureSchedule {
    /// The temperature to use at `ply`: `tau_init` strictly before `cutoff_moves`,
    /// `tau_final` at/after it. NOTE the default `tau_final = 1e-3` is ABOVE
    /// [`TAU_ARGMAX_EPS`], so it stays on the *stochastic* sampling branch of
    /// [`sample_action_by_temperature`] — yet at `tau = 1e-3` the non-max log
    /// weights shift to ~ -inf, so the result is argmax in all but pathological
    /// near-ties. Callers wanting provable-argmax late play should pass a `tau`
    /// at/below `TAU_ARGMAX_EPS` explicitly.
    #[inline]
    pub fn tau(&self, ply: u32) -> f64 {
        if ply < self.cutoff_moves {
            self.tau_init
        } else {
            self.tau_final
        }
    }
}

/// Resignation policy. A side that the search believes is hopelessly lost may
/// resign instead of playing the game out, saving self-play compute.
///
/// `enabled` defaults to **`false`**: the mechanism is present but INERT until
/// Phase 4/5 calibration explicitly turns it on. This is the conservative,
/// regression-safe default — a mis-set threshold that resigned won positions
/// would silently corrupt the value targets, so resignation stays off until its
/// false-positive rate has been measured against the `playout_fraction` of games
/// in which resignation is deliberately DISABLED (see [`resign_disabled_for_game`]).
#[derive(Clone, Copy, Debug)]
pub struct ResignConfig {
    /// Master switch. `false` (default) short-circuits [`should_resign`] to never.
    pub enabled: bool,
    /// Side-to-move value below which the side resigns (default -0.90). Strict `<`.
    pub threshold: f64,
    /// Fraction of games in which resignation is DISABLED so its false-positive
    /// rate can be measured (default 0.10). See [`resign_disabled_for_game`].
    pub playout_fraction: f64,
}

impl Default for ResignConfig {
    fn default() -> Self {
        ResignConfig {
            enabled: false,
            threshold: -0.90,
            playout_fraction: 0.10,
        }
    }
}

/// The full set of self-play hyperparameters, aggregated for convenient passing.
/// `Default` gives AZ-sane values; `c_puct` is hard-coded to match
/// [`crate::mcts::DEFAULT_C_PUCT`] (`1.5`) — duplicated here (NOT imported) to
/// keep this module mcts-free; keep the two in sync if either changes.
#[derive(Clone, Copy, Debug)]
pub struct SelfPlayParams {
    /// PUCT exploration constant passed through to the search.
    pub c_puct: f64,
    /// Simulations per move.
    pub n_sims: u32,
    /// Root Dirichlet-noise parameters.
    pub root_noise: RootNoise,
    /// Move-sampling temperature schedule.
    pub temperature: TemperatureSchedule,
    /// Resignation policy.
    pub resign: ResignConfig,
}

impl Default for SelfPlayParams {
    fn default() -> Self {
        SelfPlayParams {
            // == mcts::DEFAULT_C_PUCT; hard-coded to keep selfplay mcts-free (keep in sync).
            c_puct: 1.5,
            n_sims: 800,
            root_noise: RootNoise::default(),
            temperature: TemperatureSchedule::default(),
            resign: ResignConfig::default(),
        }
    }
}

// ====================================================================== //
// Dirichlet sampler (symmetric; every category concentration == alpha).
// ====================================================================== //

/// Draw a symmetric `Dir(alpha)` vector of length `k`: `k` i.i.d. `Gamma(alpha, 1)`
/// draws normalized to sum 1. Returns `Vec<f32>` aligned 1:1 with the caller's
/// ascending child order (the search blends `eta[i]` into child `i`'s prior).
///
/// Math is done in **f64** internally (the gamma sampler needs the precision),
/// cast to `f32` only at the final normalization boundary so the downstream blend
/// `(1-eps)*p + eps*eta` is an all-`f32` operation (bit-exact at eps = 0 / 1).
///
/// Determinism: draws a fixed number of rng values for fixed `(alpha, k)` and rng
/// state (each `sample_gamma(alpha<1, ..)` draws `u` then recurses once into the
/// acceptance-rejection loop).
///
/// Contract / edges:
/// - `k == 0` PANICS — the root is always non-terminal, hence has `>= 1` legal
///   child; `k == 0` is a caller bug, surfaced loudly.
/// - `alpha` non-finite or `<= 0` PANICS — undefined Dirichlet.
/// - `k == 1` returns `vec![1.0]` and draws NO rng (degenerate single-category).
/// - pathological underflow (`sum` non-finite or `<= 0`, statistically ~never)
///   falls back to a uniform `1/k` vector rather than dividing by zero.
pub fn sample_dirichlet(alpha: f32, k: usize, rng: &mut Rng) -> Vec<f32> {
    assert!(
        k >= 1,
        "sample_dirichlet: k must be >= 1 (root is non-terminal => has >= 1 legal child)"
    );
    assert!(
        alpha.is_finite() && alpha > 0.0,
        "sample_dirichlet: alpha must be finite and > 0, got {alpha}"
    );
    if k == 1 {
        // Degenerate single category: the whole mass is forced onto it. Draw NO
        // rng so callers that special-case the single-legal-move root stay replay-
        // aligned regardless of whether they ask for noise.
        return vec![1.0];
    }
    let a = alpha as f64;
    let mut gammas = Vec::with_capacity(k);
    let mut sum = 0.0_f64;
    for _ in 0..k {
        let g = sample_gamma(a, rng);
        sum += g;
        gammas.push(g);
    }
    // `sum > 0` rules out BOTH a zero sum and a NaN/-inf sum (NaN comparisons are
    // false), so the single guard covers every pathological case before division.
    if !(sum > 0.0) || !sum.is_finite() {
        return vec![1.0_f32 / k as f32; k];
    }
    gammas.iter().map(|&g| (g / sum) as f32).collect()
}

/// A uniform deviate STRICTLY inside the open interval `(0, 1)`.
///
/// WHY open (never exactly 0 or 1): the gamma/Box-Muller machinery feeds this into
/// `ln(u)` and `ln(u1)` — a hard 0 would produce `-inf`/`NaN` and poison the whole
/// sample. Taking the top 53 bits and adding `0.5` before dividing by `2^53`
/// centers each value in its bucket. The lower end is provably safe (min `0.5/2^53`
/// > 0), but the NAIVE upper end is NOT: when the top 53 bits are all ones,
/// `(2^53-1) + 0.5` is exactly halfway between `2^53-1` and `2^53`, so IEEE
/// round-ties-to-even rounds it UP to `2^53` and the quotient is `1.0` EXACTLY
/// (probability ~`2^-53`). That single bucket would feed a future `ln(1-u)` /
/// `1/(1-u)` consumer a `-inf`/`inf` heisenbug, so we clamp it down to the largest
/// `f64` below 1 (`1 - 2^-53`). No other value can equal that constant — the
/// next-largest deviate this function produces is `1 - 2^-52` — so the clamp only
/// ever rewrites the degenerate `1.0` case, leaving every other draw bit-identical.
/// Result is thus provably in `[0.5/2^53, 1 - 2^-53]` ⊂ `(0, 1)`.
#[inline]
fn next_open_unit(rng: &mut Rng) -> f64 {
    let u = ((rng.next_u64() >> 11) as f64 + 0.5) / 9007199254740992.0; // 2^53
    // Largest f64 strictly < 1.0 (bit pattern 0x3FEF_FFFF_FFFF_FFFF == 1 - 2^-53).
    u.min(f64::from_bits(0x3FEF_FFFF_FFFF_FFFF))
}

/// One standard-normal `N(0, 1)` deviate via Box-Muller (cosine branch).
///
/// Draws two opens and returns the cosine variate; the paired sine variate is
/// discarded so the sampler stays STATELESS (no half-used cache to thread through
/// `Rng` or to desync replay). Both inputs are open-interval, so `ln(u1)` is
/// always finite. Consumes exactly two rng draws.
#[inline]
fn sample_standard_normal(rng: &mut Rng) -> f64 {
    let u1 = next_open_unit(rng);
    let u2 = next_open_unit(rng);
    (-2.0 * u1.ln()).sqrt() * (2.0 * PI * u2).cos()
}

/// One `Gamma(shape = a, scale = 1)` deviate via Marsaglia-Tsang (2000).
///
/// For `a >= 1` this is the standard squeeze-accept rejection sampler. For
/// `a < 1` (the DEFAULT path — `alpha = 0.3` always hits it) we use the canonical
/// GSL / Marsaglia boost: draw `u` FIRST, then `gamma(a + 1) * u^(1/a)`. The draw
/// order matters for replay reproducibility, and `a + 1 >= 1` guarantees the
/// recursion bottoms out after exactly one level.
fn sample_gamma(a: f64, rng: &mut Rng) -> f64 {
    debug_assert!(a > 0.0, "sample_gamma: shape must be > 0");
    if a < 1.0 {
        // *** Draw u BEFORE the recursive gamma(a+1) — GSL/Marsaglia order. ***
        // Swapping these two draws would change the rng stream and break replay.
        let u = next_open_unit(rng);
        return sample_gamma(a + 1.0, rng) * u.powf(1.0 / a);
    }
    let d = a - 1.0 / 3.0;
    let c = 1.0 / (9.0 * d).sqrt();
    loop {
        let x = sample_standard_normal(rng);
        let v = (1.0 + c * x).powi(3);
        if v <= 0.0 {
            // Reject: cube went non-positive; redraw a fresh normal.
            continue;
        }
        let u = next_open_unit(rng);
        // Cheap squeeze test first (avoids the costly logs in the common case).
        if u < 1.0 - 0.0331 * x * x * x * x {
            return d * v;
        }
        // Exact acceptance test.
        if u.ln() < 0.5 * x * x + d * (1.0 - v + v.ln()) {
            return d * v;
        }
    }
}

// ====================================================================== //
// Temperature sampling of the played move from the visit counts.
// ====================================================================== //

/// Argmax over `visit_counts` (most visits) with the deterministic LOWEST-index
/// tie-break — an EXACT mirror of `assemble_result` / `SearchResult::best_action`.
///
/// Iterates the ascending `visit_counts` and replaces the incumbent only on a
/// STRICT `>` (using `i64` so a `0` count beats the `-1` sentinel), so on equal
/// visit counts the lowest action index wins regardless of order. Draws NO rng.
fn argmax_visits(visit_counts: &[(usize, u32)]) -> usize {
    let mut best_action = usize::MAX;
    let mut best_n: i64 = -1;
    for &(action, n) in visit_counts {
        if (n as i64) > best_n {
            best_n = n as i64;
            best_action = action;
        }
    }
    best_action
}

/// Sample a root action from `visit_counts` at temperature `tau`, returning the
/// chosen action index. The sampling distribution is the AlphaZero
/// `P(a) ∝ N(a)^(1/tau)` over the VISITED actions (an `N == 0` action has weight
/// exactly 0 and can never be chosen).
///
/// ## Why log-sum-exp with a max-shift (not the naive `exp((1/tau)·ln N)`)
/// The naive weight `N^(1/tau)` OVERFLOWS to `+inf` for any cold `tau`: at the
/// default `tau_final = 1e-3`, `N = 800` gives `exp(6684) = +inf`, and a sum of
/// infinities is `NaN`. Subtracting the maximum log-weight before exponentiating
/// divides EVERY weight by `N_max^(1/tau)` — which leaves the *normalized*
/// probabilities identical to `N^(1/tau)` — while pinning the largest weight at
/// `exp(0) = 1`, so nothing overflows at any `tau`.
///
/// ## Branches & determinism
/// - `tau <= ` [`TAU_ARGMAX_EPS`]: deterministic argmax, draws NO rng.
/// - all `N == 0` (`max_l` non-finite): argmax fallback, draws NO rng.
/// - otherwise: exactly ONE [`next_open_unit`] draw drives the cumulative pick.
///
/// Panics on an empty `visit_counts` (a searched root always has children).
pub fn sample_action_by_temperature(
    visit_counts: &[(usize, u32)],
    tau: f64,
    rng: &mut Rng,
) -> usize {
    assert!(
        !visit_counts.is_empty(),
        "sample_action_by_temperature: empty visit_counts"
    );
    if tau <= TAU_ARGMAX_EPS {
        // tau -> 0: collapse to deterministic argmax. No rng consumed.
        return argmax_visits(visit_counts);
    }
    let inv_tau = 1.0 / tau;
    // log_w_i = (1/tau) * ln(N_i); an unvisited action has weight 0 == log -inf.
    let mut logs: Vec<f64> = Vec::with_capacity(visit_counts.len());
    let mut max_l = f64::NEG_INFINITY;
    for &(_, n) in visit_counts {
        let l = if n == 0 {
            f64::NEG_INFINITY
        } else {
            inv_tau * (n as f64).ln()
        };
        if l > max_l {
            max_l = l;
        }
        logs.push(l);
    }
    if !max_l.is_finite() {
        // Every action unvisited (all N == 0): nothing to sample. No rng consumed.
        return argmax_visits(visit_counts);
    }
    // Exponentiate the max-shifted logs in place: N==0 -> exactly 0.0, N_max -> 1.0.
    let mut total = 0.0_f64;
    for l in logs.iter_mut() {
        *l = if l.is_finite() { (*l - max_l).exp() } else { 0.0 };
        total += *l;
    }
    if !(total > 0.0) || !total.is_finite() {
        // Defensive: total is normally >= 1.0 (the max-shifted peak is exp(0)=1).
        return argmax_visits(visit_counts);
    }
    let target = next_open_unit(rng) * total; // in (0, total), open
    let mut acc = 0.0_f64;
    for (i, &(action, _)) in visit_counts.iter().enumerate() {
        acc += logs[i];
        if target < acc {
            // First crossing. A zero-weight action contributes nothing to `acc`,
            // so `target < acc` can never first-cross AT it — it is never chosen.
            return action;
        }
    }
    // Floating-point fall-through (target ~ total): return the highest-index
    // VISITED action. A bare argmax could otherwise pick an unvisited action.
    for &(action, n) in visit_counts.iter().rev() {
        if n > 0 {
            return action;
        }
    }
    argmax_visits(visit_counts)
}

/// Argmax over policy PROBABILITIES — the probability-space mirror of
/// [`argmax_visits`]: strict `>` keeps the FIRST entry on exact ties, i.e.
/// the lowest action index under the ascending convention search-derived
/// policies use. Draws NO rng.
fn argmax_policy(policy: &[(usize, f32)]) -> usize {
    let mut best_action = usize::MAX;
    let mut best_p = f64::NEG_INFINITY;
    for &(action, p) in policy {
        if (p as f64) > best_p {
            best_p = p as f64;
            best_action = action;
        }
    }
    best_action
}

/// Sample a root action from a POLICY DISTRIBUTION (probabilities, not visit
/// counts) at temperature `tau` — the probability-space analogue of
/// [`sample_action_by_temperature`], used by the completed-Q target mode
/// (`QUORIDOR_GUMBEL_TARGETS`, see `selfgame::gumbel_targets_m`) where the
/// self-play move must be drawn from `run_gumbel_root`'s improved policy with
/// the SAME exploration semantics the visit sampler gives the classic path.
/// The sampling distribution is `P(a) ∝ p(a)^(1/tau)` over the positive-mass
/// actions (a `p == 0` action has weight exactly 0 and can never be chosen),
/// via the same max-shifted log-sum-exp as the visit sampler (`p^(1/tau)`
/// underflows/overflows just as badly as `N^(1/tau)` at cold `tau`).
///
/// ## Branches & determinism
/// - `tau <= ` [`TAU_ARGMAX_EPS`]: deterministic argmax ([`argmax_policy`]),
///   draws NO rng.
/// - all `p <= 0` (degenerate/empty-mass input): argmax fallback, draws NO rng.
/// - otherwise: exactly ONE [`next_open_unit`] draw drives the cumulative pick.
///
/// Panics on an empty `policy` (a searched root always has legal actions).
pub fn sample_policy_by_temperature(
    policy: &[(usize, f32)],
    tau: f64,
    rng: &mut Rng,
) -> usize {
    assert!(
        !policy.is_empty(),
        "sample_policy_by_temperature: empty policy"
    );
    if tau <= TAU_ARGMAX_EPS {
        // tau -> 0: collapse to deterministic argmax. No rng consumed.
        return argmax_policy(policy);
    }
    let inv_tau = 1.0 / tau;
    // log_w_i = (1/tau) * ln(p_i); a zero-mass action has weight 0 == log -inf.
    let mut logs: Vec<f64> = Vec::with_capacity(policy.len());
    let mut max_l = f64::NEG_INFINITY;
    for &(_, p) in policy {
        let l = if p > 0.0 {
            inv_tau * (p as f64).ln()
        } else {
            f64::NEG_INFINITY
        };
        if l > max_l {
            max_l = l;
        }
        logs.push(l);
    }
    if !max_l.is_finite() {
        // Every action zero-mass: nothing to sample. No rng consumed.
        return argmax_policy(policy);
    }
    // Exponentiate the max-shifted logs in place: p==0 -> exactly 0.0, p_max -> 1.0.
    let mut total = 0.0_f64;
    for l in logs.iter_mut() {
        *l = if l.is_finite() { (*l - max_l).exp() } else { 0.0 };
        total += *l;
    }
    if !(total > 0.0) || !total.is_finite() {
        // Defensive: total is normally >= 1.0 (the max-shifted peak is exp(0)=1).
        return argmax_policy(policy);
    }
    let target = next_open_unit(rng) * total; // in (0, total), open
    let mut acc = 0.0_f64;
    for (i, &(action, _)) in policy.iter().enumerate() {
        acc += logs[i];
        if target < acc {
            // First crossing. A zero-weight action contributes nothing to `acc`,
            // so `target < acc` can never first-cross AT it — it is never chosen.
            return action;
        }
    }
    // Floating-point fall-through (target ~ total): return the highest-index
    // positive-mass action, mirroring the visit sampler's fall-through.
    for &(action, p) in policy.iter().rev() {
        if p > 0.0 {
            return action;
        }
    }
    argmax_policy(policy)
}

// ====================================================================== //
// Resignation.
// ====================================================================== //

/// True iff the side to move should resign: `cfg.enabled && value < cfg.threshold`
/// (strict `<`). The `enabled` guard short-circuits, so a disabled config never
/// resigns regardless of value.
///
/// `value_side_to_move` is the root value in the SIDE-TO-MOVE frame (see
/// `SearchResult::root_value_side_to_move`): a losing side has value `< 0`, so it
/// can cross the negative `threshold` (default -0.90); a winning side has value
/// `> 0` and never resigns.
#[inline]
pub fn should_resign(value_side_to_move: f64, cfg: &ResignConfig) -> bool {
    cfg.enabled && value_side_to_move < cfg.threshold
}

/// Decide (randomly, from `rng`) whether a given self-play game should have
/// resignation DISABLED — i.e. be played fully out so its outcome can be compared
/// against what resignation WOULD have predicted (false-positive calibration).
///
/// Returns `true` with probability `cfg.playout_fraction`. Edge guards: `pf <= 0`
/// returns `false` (never disable; draws NO rng) and `pf >= 1` returns `true`
/// (always disable; draws NO rng); otherwise it consumes exactly one
/// [`next_open_unit`] draw.
///
/// Documented contract: a game PERMITS resignation iff
/// `cfg.enabled && !resign_disabled_for_game(cfg, rng)`. This function provides
/// only the MECHANISM; wiring it into the self-play loop is Phase 4/5.
#[inline]
pub fn resign_disabled_for_game(cfg: &ResignConfig, rng: &mut Rng) -> bool {
    if cfg.playout_fraction <= 0.0 {
        false
    } else if cfg.playout_fraction >= 1.0 {
        true
    } else {
        next_open_unit(rng) < cfg.playout_fraction
    }
}

#[cfg(test)]
mod tests {
    // `super::*` pulls in the selfplay public items AND the parent's `use crate::Rng`.
    use super::*;

    // --- 1. Dirichlet statistics (supports DONE-WHEN #1 sampler) ---------- //
    #[test]
    fn dirichlet_statistics() {
        let alpha = 0.3f32;
        let k = 5usize;
        let draws = 50_000usize;
        let mut rng = Rng::new(0xD15717);
        let mut means = vec![0.0f64; k];
        let mut sqsums = vec![0.0f64; k];
        for _ in 0..draws {
            let s = sample_dirichlet(alpha, k, &mut rng);
            assert_eq!(s.len(), k);
            let mut sum = 0.0f64;
            for (i, &v) in s.iter().enumerate() {
                assert!(v >= 0.0, "dirichlet component must be >= 0, got {v}");
                means[i] += v as f64;
                sqsums[i] += (v as f64) * (v as f64);
                sum += v as f64;
            }
            // Every individual sample is a proper distribution (sums ~ 1).
            assert!(
                (sum - 1.0).abs() < 1e-4,
                "dirichlet sample sum {sum} not within 1e-4 of 1.0"
            );
        }
        // The mean and sum-to-1 checks below are necessary but NOT sufficient to
        // validate the gamma sampler: per-component mean == 1/k and per-sample
        // sum == 1 hold for ANY symmetric i.i.d. positive-variate normalization,
        // regardless of the concentration `alpha`. The per-component VARIANCE does
        // depend on alpha — for a symmetric Dir(alpha) it is
        // (k-1)/(k^2*(k*alpha+1)) = 4/(25*2.5) = 0.064 for k=5, alpha=0.3 — so a
        // broken gamma sampler (wrong boost exponent, wrong d/c, alpha ignored)
        // would miss this even while passing the mean/sum checks.
        let expected_var = (k as f64 - 1.0) / ((k as f64).powi(2) * (k as f64 * alpha as f64 + 1.0));
        for i in 0..k {
            let mean = means[i] / draws as f64;
            // Analytic mean of a symmetric Dirichlet is 1/k = 0.2; SE ~ 0.0011 over
            // 50k draws => 0.02 is ~18 sigma, statistically rock-solid.
            assert!(
                (mean - 0.2).abs() < 0.02,
                "component {i} empirical mean {mean} not within 0.02 of 0.2"
            );
            // Population variance E[X^2] - E[X]^2. SE of this estimate over 50k
            // draws is ~5e-4 (mu4 - mu2^2 ~ 0.0115), so 0.01 is ~20 sigma.
            let var = sqsums[i] / draws as f64 - mean * mean;
            assert!(
                (var - expected_var).abs() < 0.01,
                "component {i} empirical variance {var} not within 0.01 of {expected_var} \
                 (alpha-dependent: catches a broken gamma sampler)"
            );
        }
    }

    // --- 2. k == 1 degenerate --------------------------------------------- //
    #[test]
    fn dirichlet_k1() {
        assert_eq!(sample_dirichlet(0.3, 1, &mut Rng::new(1)), vec![1.0]);
    }

    // --- 3. k == 0 panics ------------------------------------------------- //
    #[test]
    #[should_panic(expected = "k must be >= 1")]
    fn dirichlet_k0_panics() {
        sample_dirichlet(0.3, 0, &mut Rng::new(1));
    }

    // --- 4. bad alpha panics ---------------------------------------------- //
    #[test]
    #[should_panic(expected = "alpha must be finite and > 0")]
    fn dirichlet_bad_alpha_panics() {
        sample_dirichlet(0.0, 5, &mut Rng::new(1));
    }

    // --- 5. determinism --------------------------------------------------- //
    #[test]
    fn dirichlet_determinism() {
        let a = sample_dirichlet(0.3, 6, &mut Rng::new(42));
        let b = sample_dirichlet(0.3, 6, &mut Rng::new(42));
        // Bit-exact equality on the same seed.
        let abits: Vec<u32> = a.iter().map(|v| v.to_bits()).collect();
        let bbits: Vec<u32> = b.iter().map(|v| v.to_bits()).collect();
        assert_eq!(abits, bbits, "same seed must reproduce identical Dirichlet");
        // Two different seeds must differ in at least one component.
        let c = sample_dirichlet(0.3, 6, &mut Rng::new(43));
        let cbits: Vec<u32> = c.iter().map(|v| v.to_bits()).collect();
        assert_ne!(abits, cbits, "different seeds must give different draws");
    }

    // --- 6. temperature frequencies (DONE-WHEN #2) ------------------------ //
    #[test]
    fn temperature_frequencies() {
        let vc = [(0usize, 0u32), (1, 10), (2, 30), (3, 60)];
        let mut rng = Rng::new(0x7E3907);

        // (a) tau = 1.0: P(a) = N/sum(N) = [0, 0.1, 0.3, 0.6]. Action 0 (N==0)
        //     must be sampled EXACTLY zero times.
        let draws = 100_000usize;
        let mut counts = [0usize; 4];
        for _ in 0..draws {
            let a = sample_action_by_temperature(&vc, 1.0, &mut rng);
            counts[a] += 1;
        }
        assert_eq!(counts[0], 0, "tau=1: zero-visit action 0 must never be sampled");
        let expected = [0.0, 0.1, 0.3, 0.6];
        for a in 0..4 {
            let f = counts[a] as f64 / draws as f64;
            assert!(
                (f - expected[a]).abs() < 0.02,
                "tau=1: action {a} freq {f} not within 0.02 of {}",
                expected[a]
            );
        }

        // (b) tau = 1e-9: argmax on EVERY draw -> action 3.
        for _ in 0..1_000 {
            assert_eq!(sample_action_by_temperature(&vc, 1e-9, &mut rng), 3);
        }

        // (c) tau = 1e6: ~uniform over the VISITED actions {1,2,3}; action 0 never.
        let mut counts2 = [0usize; 4];
        for _ in 0..draws {
            let a = sample_action_by_temperature(&vc, 1e6, &mut rng);
            counts2[a] += 1;
        }
        assert_eq!(counts2[0], 0, "tau large: zero-visit action 0 must never be sampled");
        for a in 1..4 {
            let f = counts2[a] as f64 / draws as f64;
            assert!(
                (f - 1.0 / 3.0).abs() < 0.02,
                "tau large: action {a} freq {f} not within 0.02 of 1/3"
            );
        }
    }

    // --- 6b. empty visit_counts panics (guard) ---------------------------- //
    #[test]
    #[should_panic(expected = "empty visit_counts")]
    fn temperature_empty_panics() {
        sample_action_by_temperature(&[], 1.0, &mut Rng::new(1));
    }

    // --- 6c. all-zero visits => argmax/lowest-index fallback (guard) ------- //
    #[test]
    fn temperature_all_zero_argmax_fallback() {
        // tau = 1.0 (stochastic branch), but every N == 0 => max_l stays -inf =>
        // the `!max_l.is_finite()` guard returns argmax_visits with lowest-index
        // tie-break (action 2). No rng is consumed on this path.
        let vc = [(2usize, 0u32), (5, 0)];
        let mut rng = Rng::new(123);
        for _ in 0..100 {
            assert_eq!(sample_action_by_temperature(&vc, 1.0, &mut rng), 2);
        }
    }

    // --- 7. tie-break to lowest index ------------------------------------- //
    #[test]
    fn temperature_tie_lowest_index() {
        let vc = [(2usize, 5u32), (5, 5)];
        let mut rng = Rng::new(99);
        for _ in 0..1_000 {
            assert_eq!(sample_action_by_temperature(&vc, 1e-9, &mut rng), 2);
        }
    }

    // --- 8. determinism --------------------------------------------------- //
    #[test]
    fn temperature_determinism() {
        let vc = [(0usize, 5u32), (1, 15), (2, 25), (3, 5)];
        let mut r1 = Rng::new(0xABCDEF);
        let mut r2 = Rng::new(0xABCDEF);
        for _ in 0..1_000 {
            assert_eq!(
                sample_action_by_temperature(&vc, 1.0, &mut r1),
                sample_action_by_temperature(&vc, 1.0, &mut r2)
            );
        }
    }

    // --- 8b. policy-distribution sampler (completed-Q target mode) --------- //
    /// [`sample_policy_by_temperature`] must mirror the visit sampler's
    /// contract on a probability input: tau=1 reproduces the distribution,
    /// zero-mass actions are never chosen, tau<=eps is deterministic argmax
    /// (lowest-index tie-break) drawing NO rng, and equal seeds sample equal
    /// actions.
    #[test]
    fn policy_temperature_semantics() {
        let pol = [(0usize, 0.0f32), (1, 0.1), (2, 0.3), (3, 0.6)];
        let mut rng = Rng::new(0x60B8E1);

        // (a) tau = 1.0: P(a) = p(a); zero-mass action 0 EXACTLY never.
        let draws = 100_000usize;
        let mut counts = [0usize; 4];
        for _ in 0..draws {
            counts[sample_policy_by_temperature(&pol, 1.0, &mut rng)] += 1;
        }
        assert_eq!(counts[0], 0, "tau=1: zero-mass action 0 must never be sampled");
        let expected = [0.0, 0.1, 0.3, 0.6];
        for a in 0..4 {
            let f = counts[a] as f64 / draws as f64;
            assert!(
                (f - expected[a]).abs() < 0.02,
                "tau=1: action {a} freq {f} not within 0.02 of {}",
                expected[a]
            );
        }

        // (b) tau <= eps: argmax every draw, and NO rng consumed (the rng
        // must advance identically to a fresh same-seed rng afterwards).
        let mut r_argmax = Rng::new(0xFEED);
        for _ in 0..1_000 {
            assert_eq!(sample_policy_by_temperature(&pol, 1e-9, &mut r_argmax), 3);
        }
        assert_eq!(
            r_argmax.next_u64(),
            Rng::new(0xFEED).next_u64(),
            "argmax branch must draw no rng"
        );

        // (c) exact-tie argmax keeps the FIRST entry (strict `>`, the exact
        // mirror of `argmax_visits` — lowest action index under the ascending
        // convention search results use).
        let tie = [(1usize, 0.5f32), (4, 0.5)];
        assert_eq!(sample_policy_by_temperature(&tie, 1e-9, &mut rng), 1);

        // (d) all-zero mass: argmax fallback (first entry), no rng.
        let dead = [(3usize, 0.0f32), (7, 0.0)];
        for _ in 0..100 {
            assert_eq!(sample_policy_by_temperature(&dead, 1.0, &mut rng), 3);
        }

        // (e) determinism: equal seeds, equal draws.
        let mut r1 = Rng::new(0xABC123);
        let mut r2 = Rng::new(0xABC123);
        for _ in 0..1_000 {
            assert_eq!(
                sample_policy_by_temperature(&pol, 0.7, &mut r1),
                sample_policy_by_temperature(&pol, 0.7, &mut r2)
            );
        }
    }

    // --- 8c. empty policy panics (guard) ----------------------------------- //
    #[test]
    #[should_panic(expected = "empty policy")]
    fn policy_temperature_empty_panics() {
        sample_policy_by_temperature(&[], 1.0, &mut Rng::new(1));
    }

    // --- 9. schedule ------------------------------------------------------ //
    #[test]
    fn temperature_schedule() {
        let s = TemperatureSchedule::default();
        assert_eq!(s.tau(0), 1.0);
        assert_eq!(s.tau(29), 1.0);
        assert_eq!(s.tau(30), 1e-3);
        assert_eq!(s.tau(100), 1e-3);
    }

    // --- 10. resign predicate --------------------------------------------- //
    #[test]
    fn resign_predicate() {
        let cfg = ResignConfig {
            enabled: true,
            threshold: -0.90,
            playout_fraction: 0.10,
        };
        assert!(should_resign(-0.95, &cfg));
        assert!(!should_resign(-0.90, &cfg)); // strict <
        assert!(!should_resign(-0.50, &cfg));
        assert!(!should_resign(0.80, &cfg));
        let off = ResignConfig {
            enabled: false,
            ..cfg
        };
        assert!(!should_resign(-0.99, &off));
    }

    // --- 11. resign disabled fraction ------------------------------------- //
    #[test]
    fn resign_disabled_fraction() {
        let cfg = ResignConfig {
            enabled: true,
            threshold: -0.90,
            playout_fraction: 0.10,
        };
        let draws = 50_000usize;
        let mut rng = Rng::new(0x4E5160);
        let mut disabled = 0usize;
        for _ in 0..draws {
            if resign_disabled_for_game(&cfg, &mut rng) {
                disabled += 1;
            }
        }
        let rate = disabled as f64 / draws as f64;
        // SE ~ 0.0013 over 50k => 0.01 is ~7.5 sigma.
        assert!(
            (rate - 0.10).abs() < 0.01,
            "disable rate {rate} not within 0.01 of 0.10"
        );

        // pf = 0.0 -> never disabled (and draws no rng).
        let never = ResignConfig {
            playout_fraction: 0.0,
            ..cfg
        };
        let mut r0 = Rng::new(1);
        for _ in 0..20 {
            assert!(!resign_disabled_for_game(&never, &mut r0));
        }
        // pf = 1.0 -> always disabled.
        let always = ResignConfig {
            playout_fraction: 1.0,
            ..cfg
        };
        let mut r1 = Rng::new(1);
        for _ in 0..20 {
            assert!(resign_disabled_for_game(&always, &mut r1));
        }
        // Same seed reproduces the identical disable/enable sequence.
        let mut ra = Rng::new(0xFEED);
        let mut rb = Rng::new(0xFEED);
        for _ in 0..1_000 {
            assert_eq!(
                resign_disabled_for_game(&cfg, &mut ra),
                resign_disabled_for_game(&cfg, &mut rb)
            );
        }
    }
}
