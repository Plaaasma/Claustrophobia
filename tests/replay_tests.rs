//! Phase 4.2 integration tests — replay buffer + dataset.
//!
//! Independent, black-box coverage of the three STAGES.md "done-when" gates,
//! written against the crate's PUBLIC API only (no `#[cfg(test)]` helpers, no
//! private fields). The buffer's internal FIFO order is not observable through the
//! public surface, so eviction is verified by drawing batches and inspecting which
//! tagged samples survive (the observable consequence of FIFO eviction: the oldest
//! samples are gone, the newest remain).
//!
//! Gate 1 — buffer caps + FIFO eviction order.
//! Gate 2 — batches have the right shapes.
//! Gate 3 — mirrored samples are legal/consistent. This is checked against an
//! independently-constructed, physically left-right-reflected `GameState` `R(s)`
//! built purely from the public API (`with_pawns` + `setup_wall(slot^7, ..)`),
//! covering the tensor, the policy/legality remap, and per-move reconstruction.

use std::collections::HashSet;

use quoridor::{
    encode, index_to_move, legal_mask, mirror_action, mirror_sample, mirror_state,
    mirror_state_into, random_state, GameState, ReplayBuffer, Rng, Sample, ACTION_COUNT,
    H_WALL_BASE, PAWN_ACTIONS, TENSOR_LEN, V_WALL_BASE, WALL_SLOTS,
};

// ---------------------------------------------------------------------------
// Helpers (all on the public API).
// ---------------------------------------------------------------------------

/// Physical left-right reflection of a cell: keep the row, flip the column
/// (`col -> 8 - col`).
fn mc(c: u8) -> u8 {
    (c / 9) * 9 + (8 - c % 9)
}

/// Ground-truth physical left-right reflection `R(s)` of a `GameState`, built ONLY
/// from the public API so the test stays black-box. `R` of a legal position is
/// legal (left-right reflection is a board symmetry): pawns reflect via [`mc`],
/// every wall slot `s` maps to `s ^ 7` within its orientation (flip the slot
/// column `sc -> 7 - sc`, keep `sr`), side and inventories are unchanged.
fn reflect_state(s: &GameState) -> GameState {
    let mut r = GameState::with_pawns(mc(s.pawn[0]), mc(s.pawn[1]), s.side);
    let mut h = s.wall_h;
    while h != 0 {
        let slot = h.trailing_zeros() as usize;
        r.setup_wall(slot ^ 7, true);
        h &= h - 1;
    }
    let mut v = s.wall_v;
    while v != 0 {
        let slot = v.trailing_zeros() as usize;
        r.setup_wall(slot ^ 7, false);
        v &= v - 1;
    }
    // `setup_wall` deliberately leaves `walls_left` alone; copy the real counts so
    // wall-move generation (which gates on `walls_left > 0`) matches `s`.
    r.walls_left = s.walls_left;
    r
}

/// A sample tagged with a distinct integer id in `state[0]` and `value`, so FIFO
/// eviction can be checked by which ids survive. `player` alternates to prove it is
/// carried through verbatim.
fn tagged(id: u32) -> Sample {
    let mut state = [0.0f32; TENSOR_LEN];
    state[0] = id as f32;
    Sample {
        state,
        policy: [0.0f32; ACTION_COUNT],
        player: (id % 2) as u8,
        value: id as f32,
        aux: [0.0; 2],
    }
}

/// A realistic "searched" sample: the encoded position plus a policy that is
/// uniform over `s`'s legal actions and exactly `0.0` everywhere else (the support
/// invariant a real MCTS target satisfies).
fn searched_sample(s: &GameState) -> Sample {
    let mask = legal_mask(s);
    let n = mask.iter().filter(|&&b| b).count().max(1) as f32;
    let mut policy = [0.0f32; ACTION_COUNT];
    for (a, slot) in policy.iter_mut().enumerate() {
        if mask[a] {
            *slot = 1.0 / n;
        }
    }
    Sample {
        state: encode(s),
        policy,
        player: s.side,
        value: 0.37, // arbitrary nonzero, must survive a mirror unchanged
        aux: [0.0; 2],
    }
}

/// Collect the distinct `state[0]`/`value` id tags currently reachable in `b` by
/// drawing a large unmirrored batch. With a fixed seed and `draws` far exceeding
/// the buffer size, every surviving sample is hit (sampling is uniform with
/// replacement), so the returned set is exactly the live FIFO window.
fn live_ids(b: &ReplayBuffer, draws: usize, seed: u64) -> HashSet<u32> {
    let mut rng = Rng::new(seed);
    let batch = b.sample_batch(draws, 0.0, &mut rng);
    let mut ids = HashSet::new();
    for k in 0..batch.size {
        // The tag lives in state[0]; values must agree (both encode the id).
        let s0 = batch.states[k * TENSOR_LEN].round() as u32;
        assert_eq!(
            batch.values[k].round() as u32,
            s0,
            "tag mismatch: state[0] and value disagree"
        );
        ids.insert(s0);
    }
    ids
}

// ---------------------------------------------------------------------------
// Gate 1: buffer caps correctly + FIFO eviction order.
// ---------------------------------------------------------------------------

#[test]
fn gate1_buffer_caps_and_fifo_eviction() {
    let cap = 4;
    let mut b = ReplayBuffer::new(cap);
    assert_eq!(b.capacity(), cap);
    assert_eq!(b.len(), 0);
    assert!(b.is_empty());

    // Push ids 0..10 into a cap-4 buffer. FIFO eviction must keep the last four.
    for id in 0..10u32 {
        b.push(tagged(id));
    }
    assert_eq!(b.len(), cap, "len must saturate at capacity");
    assert_eq!(b.capacity(), cap, "capacity is immutable");

    let survivors = live_ids(&b, 4000, 0xA11CE);
    let expected: HashSet<u32> = (6..10).collect();
    assert_eq!(
        survivors, expected,
        "FIFO eviction wrong: oldest (0..6) must be gone, newest (6..10) kept"
    );
    for evicted in 0..6 {
        assert!(
            !survivors.contains(&evicted),
            "evicted id {evicted} still present (not FIFO)"
        );
    }

    // clear() empties the window but preserves capacity.
    b.clear();
    assert!(b.is_empty());
    assert_eq!(b.len(), 0);
    assert_eq!(b.capacity(), cap);
}

#[test]
fn gate1_capacity_one_keeps_only_newest() {
    // A cap-1 buffer is the sharpest FIFO test: each push must drop the previous.
    let mut b = ReplayBuffer::new(1);
    b.push(tagged(11));
    b.push(tagged(22));
    assert_eq!(b.len(), 1);
    let survivors = live_ids(&b, 64, 0xBEEF);
    let expected: HashSet<u32> = [22].into_iter().collect();
    assert_eq!(survivors, expected, "cap-1 buffer must hold only the newest push");
}

#[test]
fn gate1_extend_respects_capacity() {
    let mut b = ReplayBuffer::new(3);
    b.extend((0..8u32).map(tagged));
    assert_eq!(b.len(), 3, "extend must not exceed capacity");
    let survivors = live_ids(&b, 3000, 0xC0FFEE);
    let expected: HashSet<u32> = (5..8).collect();
    assert_eq!(survivors, expected, "extend must keep the last `capacity` items in FIFO order");
}

// ---------------------------------------------------------------------------
// Gate 2: batches have the right shapes.
// ---------------------------------------------------------------------------

#[test]
fn gate2_batch_shapes() {
    let mut b = ReplayBuffer::new(64);
    let mut rng = Rng::new(0x1234);
    // Fill with real samples so the flattened tensors are genuine, not all-zero.
    for _ in 0..40 {
        let plies = rng.below(40);
        let s = random_state(&mut rng, plies);
        b.push(searched_sample(&s));
    }
    for &bs in &[1usize, 5, 13, 64, 100] {
        for &mp in &[0.0f64, 0.5, 1.0] {
            let batch = b.sample_batch(bs, mp, &mut rng);
            assert_eq!(batch.size, bs, "batch.size");
            assert_eq!(batch.states.len(), bs * TENSOR_LEN, "states flat length");
            assert_eq!(batch.policies.len(), bs * ACTION_COUNT, "policies flat length");
            assert_eq!(batch.values.len(), bs, "values length");
            assert_eq!(batch.players.len(), bs, "players length");
        }
    }
}

#[test]
#[should_panic]
fn gate2_empty_buffer_sample_panics() {
    let b = ReplayBuffer::new(8);
    let mut rng = Rng::new(7);
    let _ = b.sample_batch(4, 0.0, &mut rng);
}

// ---------------------------------------------------------------------------
// Gate 3a: mirror_action is a self-inverse bijection over 0..ACTION_COUNT, and
// its structure matches the documented left-right reflection.
// ---------------------------------------------------------------------------

#[test]
fn gate3_mirror_action_is_self_inverse_bijection() {
    let mut hit = [false; ACTION_COUNT];
    for a in 0..ACTION_COUNT {
        let m = mirror_action(a);
        assert!(m < ACTION_COUNT, "image {m} out of range for {a}");
        assert!(!hit[m], "mirror_action not injective: collision at {m}");
        hit[m] = true;
        assert_eq!(mirror_action(m), a, "mirror_action not self-inverse at {a}");
    }
    assert!(hit.iter().all(|&x| x), "mirror_action not surjective");
}

#[test]
fn gate3_mirror_pawn_reflects_column() {
    // A pawn-destination action r*9+c must mirror to r*9+(8-c): row preserved,
    // column reflected across the board's vertical center line.
    for i in 0..PAWN_ACTIONS {
        let (r, c) = (i / 9, i % 9);
        let j = mirror_action(i);
        assert_eq!(j / 9, r, "pawn dest row changed at {i}");
        assert_eq!(j % 9, 8 - c, "pawn dest col not reflected at {i}");
        assert_eq!(mirror_action(j), i, "pawn mirror not self-inverse at {i}");
    }
}

#[test]
fn gate3_mirror_action_wall_structure() {
    // Each wall action maps within its own H/V block; the slot column flips
    // (sc -> 7 - sc) while the slot row sr is preserved.
    for s in 0..WALL_SLOTS {
        let (sr, sc) = (s / 8, s % 8);

        let hi = H_WALL_BASE + s;
        let mh = mirror_action(hi);
        assert!(
            (H_WALL_BASE..V_WALL_BASE).contains(&mh),
            "H wall action left the H block"
        );
        let ms = mh - H_WALL_BASE;
        assert_eq!(ms / 8, sr, "H wall slot row changed");
        assert_eq!(ms % 8, 7 - sc, "H wall slot col not reflected");
        assert_eq!(ms, s ^ 7, "H wall slot must be s ^ 7");

        let vi = V_WALL_BASE + s;
        let mv = mirror_action(vi);
        assert!((V_WALL_BASE..ACTION_COUNT).contains(&mv), "V wall action left the V block");
        let ms = mv - V_WALL_BASE;
        assert_eq!(ms / 8, sr, "V wall slot row changed");
        assert_eq!(ms % 8, 7 - sc, "V wall slot col not reflected");
        assert_eq!(ms, s ^ 7, "V wall slot must be s ^ 7");
    }
}

// ---------------------------------------------------------------------------
// Gate 3b: the crux — tensor + legality + per-move consistency, cross-checked
// against the independently-built physically reflected state R(s).
// ---------------------------------------------------------------------------

#[test]
fn gate3_mirror_consistent_with_reflected_state() {
    let mut rng = Rng::new(0xD15EA5E);
    let (mut saw_s0, mut saw_s1, mut saw_walls, mut saw_pawn, mut saw_wall_mv) =
        (false, false, false, false, false);

    for _ in 0..900 {
        // Bias toward longer games so walls actually appear on the board.
        let plies = 6 + rng.below(78);
        let s = random_state(&mut rng, plies);
        let r = reflect_state(&s);

        if s.side == 0 {
            saw_s0 = true;
        } else {
            saw_s1 = true;
        }
        if s.wall_h != 0 || s.wall_v != 0 {
            saw_walls = true;
        }

        // (i) Tensor: M(encode(s)) == encode(R(s)), via both API forms, and the
        //     mirror is self-inverse on the tensor.
        let enc = encode(&s);
        let owned = mirror_state(&enc);
        let mut into = [0.0f32; TENSOR_LEN];
        mirror_state_into(&enc, &mut into);
        assert_eq!(owned, into, "mirror_state vs mirror_state_into disagree");
        assert_eq!(
            owned.as_slice(),
            encode(&r).as_slice(),
            "mirror_state(encode(s)) != encode(reflect(s)) for {s:?}"
        );
        assert_eq!(
            mirror_state(&owned).as_slice(),
            enc.as_slice(),
            "tensor mirror not self-inverse for {s:?}"
        );

        // (ii) Legality: mirror_action applied to legal(s) reproduces legal(R(s)).
        let ms = legal_mask(&s);
        let mr = legal_mask(&r);
        let mut mapped = [false; ACTION_COUNT];
        for (a, &legal) in ms.iter().enumerate() {
            if legal {
                mapped[mirror_action(a)] = true;
            }
        }
        assert_eq!(mapped, mr, "mirrored legal set != legal(reflect(s)) for {s:?}");
        assert_eq!(
            ms.iter().filter(|&&b| b).count(),
            mr.iter().filter(|&&b| b).count(),
            "legal move count not preserved by reflection"
        );

        // (iii) Per-move: index_to_move(R(s), mirror_action(a)) is the physical
        //       reflection of index_to_move(s, a) for every legal a.
        for (a, &legal) in ms.iter().enumerate() {
            if !legal {
                continue;
            }
            let mv = index_to_move(&s, a).expect("legal action must reconstruct");
            let mv_r = index_to_move(&r, mirror_action(a))
                .expect("mirrored legal action must reconstruct");
            if mv.is_wall() {
                saw_wall_mv = true;
                assert!(mv_r.is_wall(), "reflected wall move lost its wall flag");
                assert_eq!(mv_r.horiz(), mv.horiz(), "wall orientation changed under reflection");
                assert_eq!(mv_r.slot(), mv.slot() ^ 7, "wall slot not reflected (s ^ 7)");
            } else {
                saw_pawn = true;
                assert!(!mv_r.is_wall(), "reflected pawn move became a wall");
                assert_eq!(mv_r.dest(), mc(mv.dest()), "pawn destination not reflected");
            }
        }
    }

    assert!(saw_s0 && saw_s1, "coverage gap: need both side-to-move values");
    assert!(saw_walls, "coverage gap: need positions with walls on the board");
    assert!(saw_pawn, "coverage gap: need at least one pawn move checked");
    assert!(saw_wall_mv, "coverage gap: need at least one wall move checked");
}

// ---------------------------------------------------------------------------
// Gate 3c: mirror_sample round-trips; value & player are reflection-invariant;
// state/policy transform exactly as the per-field helpers prescribe.
// ---------------------------------------------------------------------------

#[test]
fn gate3_mirror_sample_round_trips_and_invariants() {
    let mut rng = Rng::new(0x5EED_5EED);
    for _ in 0..300 {
        let plies = rng.below(60);
        let s = random_state(&mut rng, plies);
        let sample = searched_sample(&s);
        let once = mirror_sample(&sample);
        let twice = mirror_sample(&once);

        // Applying the mirror twice is the identity in all four fields.
        assert_eq!(twice.state, sample.state, "state did not round-trip");
        assert_eq!(twice.policy, sample.policy, "policy did not round-trip");
        assert_eq!(twice.player, sample.player, "player did not round-trip");
        assert_eq!(twice.value, sample.value, "value did not round-trip");

        // A single mirror leaves value and player untouched (reflection-invariant).
        assert_eq!(once.value, sample.value, "value changed under a single mirror");
        assert_eq!(once.player, sample.player, "player changed under a single mirror");

        // The single mirror's state equals the tensor mirror of the original...
        assert_eq!(
            once.state.as_slice(),
            mirror_state(&sample.state).as_slice(),
            "mirror_sample.state != mirror_state(sample.state)"
        );
        // ...and its policy is the action-permuted original: out[mirror_action(a)] = in[a].
        for a in 0..ACTION_COUNT {
            assert_eq!(
                once.policy[mirror_action(a)], sample.policy[a],
                "policy not permuted by mirror_action at {a}"
            );
        }
    }
}

// ---------------------------------------------------------------------------
// Gate 3d: a real searched sample's mirror has policy nonzero EXACTLY on the
// legal actions of the reflected position (consistency = mirrored data is legal).
// ---------------------------------------------------------------------------

#[test]
fn gate3_mirrored_sample_support_matches_reflected_legal() {
    let mut rng = Rng::new(0xDA7A_BA5E);
    for _ in 0..300 {
        let plies = rng.below(60);
        let s = random_state(&mut rng, plies);
        let r = reflect_state(&s);
        let sample = searched_sample(&s); // support == legal(s) by construction
        let mirrored = mirror_sample(&sample);
        let mr = legal_mask(&r);

        let mut support = 0usize;
        for (a, &mr_legal) in mr.iter().enumerate() {
            let nz = mirrored.policy[a] != 0.0;
            // support(mirror) == mirror_action(support(original)) ...
            assert_eq!(
                nz,
                sample.policy[mirror_action(a)] != 0.0,
                "mirrored support != mirror_action(original support) at {a}"
            );
            // ... and that support is exactly the reflected legal set.
            assert_eq!(nz, mr_legal, "mirrored policy support != legal(reflect(s)) at {a}");
            if nz {
                support += 1;
            }
        }
        assert_eq!(
            support,
            mr.iter().filter(|&&b| b).count(),
            "mirrored support size != reflected legal count"
        );
    }
}

// ---------------------------------------------------------------------------
// sample_batch mirror behaviour: extremes (0/1) are exact, and the in-between
// probability really mixes originals and mirrors.
// ---------------------------------------------------------------------------

#[test]
fn batch_mirror_prob_extremes_are_exact() {
    let mut rng = Rng::new(0xF00D_F00D);
    let s = random_state(&mut rng, 22);
    let sample = searched_sample(&s);
    let mirrored = mirror_sample(&sample);
    let mut b = ReplayBuffer::new(1);
    b.push(sample.clone());

    // mirror_prob == 0: every draw is the original, verbatim.
    let b0 = b.sample_batch(5, 0.0, &mut rng);
    for k in 0..b0.size {
        assert_eq!(&b0.states[k * TENSOR_LEN..(k + 1) * TENSOR_LEN], &sample.state[..]);
        assert_eq!(&b0.policies[k * ACTION_COUNT..(k + 1) * ACTION_COUNT], &sample.policy[..]);
        assert_eq!(b0.values[k], sample.value);
        assert_eq!(b0.players[k], sample.player);
    }

    // mirror_prob == 1: every draw is the mirror, verbatim (value/player invariant).
    let b1 = b.sample_batch(5, 1.0, &mut rng);
    for k in 0..b1.size {
        assert_eq!(&b1.states[k * TENSOR_LEN..(k + 1) * TENSOR_LEN], &mirrored.state[..]);
        assert_eq!(&b1.policies[k * ACTION_COUNT..(k + 1) * ACTION_COUNT], &mirrored.policy[..]);
        assert_eq!(b1.values[k], sample.value);
        assert_eq!(b1.players[k], sample.player);
    }

    // out-of-range probabilities are clamped: <0 behaves like 0, >1 like 1.
    let bneg = b.sample_batch(3, -2.0, &mut rng);
    for k in 0..bneg.size {
        assert_eq!(&bneg.states[k * TENSOR_LEN..(k + 1) * TENSOR_LEN], &sample.state[..]);
    }
    let bhi = b.sample_batch(3, 5.0, &mut rng);
    for k in 0..bhi.size {
        assert_eq!(&bhi.states[k * TENSOR_LEN..(k + 1) * TENSOR_LEN], &mirrored.state[..]);
    }
}

#[test]
fn batch_mirror_prob_half_mixes_original_and_mirror() {
    let mut rng = Rng::new(0x9911_2233);
    let s = random_state(&mut rng, 30);
    let sample = searched_sample(&s);
    let mirrored = mirror_sample(&sample);
    let mut b = ReplayBuffer::new(1);
    b.push(sample.clone());

    // Skip if the position is left-right symmetric (mirror == original): then there
    // is nothing to distinguish and the "both occur" assertion is vacuous.
    let symmetric = sample.state == mirrored.state;

    let batch = b.sample_batch(400, 0.5, &mut rng);
    let (mut n_orig, mut n_mirror) = (0usize, 0usize);
    for k in 0..batch.size {
        let st = &batch.states[k * TENSOR_LEN..(k + 1) * TENSOR_LEN];
        let pol = &batch.policies[k * ACTION_COUNT..(k + 1) * ACTION_COUNT];
        let is_orig = st == &sample.state[..] && pol == &sample.policy[..];
        let is_mirror = st == &mirrored.state[..] && pol == &mirrored.policy[..];
        assert!(
            is_orig || is_mirror,
            "draw {k} is neither the original nor its mirror"
        );
        // value/player are invariant under the mirror, so always the sample's.
        assert_eq!(batch.values[k], sample.value);
        assert_eq!(batch.players[k], sample.player);
        if is_orig {
            n_orig += 1;
        }
        if is_mirror {
            n_mirror += 1;
        }
    }
    if symmetric {
        // Symmetric position: every draw counts as both; just confirm full coverage.
        assert_eq!(n_orig, batch.size);
        assert_eq!(n_mirror, batch.size);
    } else {
        assert!(n_orig > 0, "mirror_prob 0.5 never produced an original (n=400)");
        assert!(n_mirror > 0, "mirror_prob 0.5 never produced a mirror (n=400)");
        assert_eq!(n_orig + n_mirror, batch.size, "every draw must be exactly one of the two");
    }
}
