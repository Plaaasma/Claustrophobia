//! sm_121 engine drop-in-evaluator gate (Rust side) — `nn-sm121`, Linux, linked.
//!
//! NOTE on parity: the authoritative *numeric* parity of the sm_121 engine vs the
//! torch forward on the SAME folded weights is pinned by the C harness
//! `csrc/sm121/test_engine.cpp` (fp32 PASS at max|Δlogit|=1.8e-4 vs the dumped
//! `parity_*.bin` reference). That reference network (`python/artifacts/sm121/
//! weights.bin`) is a deterministically-randomised QuoridorNet — deliberately
//! NOT the trained `model.pt` — so a torch(model.pt)-vs-sm121(weights.bin)
//! comparison is meaningless and is intentionally not done here.
//!
//! What this Rust gate guarantees is the DROP-IN integration contract the MCTS
//! search relies on, identical in spirit to the torch evaluator's equivalence
//! gates:
//!   * legal distribution — priors are exactly the legal actions and sum to 1;
//!   * determinism        — same states twice -> identical results;
//!   * solo == batch       — `evaluate` (length-1) matches the batched row.
//!
//! Skips gracefully if the engine weights are absent.
#![cfg(all(feature = "nn-sm121", target_os = "linux", sm121_engine))]

use quoridor::nn_sm121::Sm121Evaluator;
use quoridor::{legal_mask, random_state, GameState, Rng, ACTION_COUNT};

const SM121_DIR: &str = "python/artifacts/sm121";

fn present() -> bool {
    std::path::Path::new(&format!("{SM121_DIR}/weights.bin")).exists()
}

fn sample_states() -> Vec<GameState> {
    let mut rng = Rng::new(0xBADC0FFEE);
    let mut states = Vec::new();
    for _ in 0..96 {
        let s = random_state(&mut rng, 14);
        if !s.is_terminal() {
            states.push(s);
        }
    }
    assert!(!states.is_empty(), "no non-terminal sample states");
    states
}

#[test]
fn sm121_legal_distribution() {
    if !present() {
        eprintln!("SKIP: {SM121_DIR}/weights.bin missing");
        return;
    }
    let states = sample_states();
    // fp32 (1) = the tight, fully-deterministic path.
    let ev = Sm121Evaluator::with_capacity_mode(SM121_DIR, states.len(), 1).expect("sm121 load");
    let out = ev.evaluate_batch(&states);
    assert_eq!(out.len(), states.len());

    for (s, (priors, value)) in states.iter().zip(out.iter()) {
        let mask = legal_mask(s);
        let n_legal = (0..ACTION_COUNT).filter(|&i| mask[i]).count();
        // exactly the legal actions, each exactly once, in ascending order
        assert_eq!(priors.len(), n_legal, "prior count != legal count");
        let mut prev = None;
        let mut sum = 0.0f32;
        for &(idx, p) in priors {
            assert!(mask[idx], "prior on an illegal action {idx}");
            assert!(prev.map_or(true, |q| idx > q), "priors not ascending");
            assert!(p >= 0.0 && p <= 1.0, "prior {p} out of [0,1]");
            prev = Some(idx);
            sum += p;
        }
        assert!((sum - 1.0).abs() < 1e-4, "priors sum {sum} != 1");
        assert!((-1.0..=1.0).contains(value), "value {value} out of [-1,1]");
    }
    eprintln!("sm121 legal-distribution gate: {} rows OK", states.len());
}

#[test]
fn sm121_deterministic_and_solo_eq_batch() {
    if !present() {
        eprintln!("SKIP: {SM121_DIR}/weights.bin missing");
        return;
    }
    let states = sample_states();
    let ev = Sm121Evaluator::with_capacity_mode(SM121_DIR, states.len(), 1).expect("sm121 load");

    // determinism: the same batch twice is bit-identical (fixed input + graph).
    let a = ev.evaluate_batch(&states);
    let b = ev.evaluate_batch(&states);
    assert_eq!(a, b, "engine forward is not deterministic");

    // solo (length-1 evaluate) == the corresponding batched row.
    use quoridor::mcts::Evaluator;
    for (i, s) in states.iter().enumerate().take(16) {
        let solo = ev.evaluate(s);
        assert_eq!(solo, a[i], "solo evaluate != batched row {i}");
    }
    eprintln!("sm121 determinism + solo==batch gate: OK");
}
