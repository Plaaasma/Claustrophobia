//! Phase 4.2 — replay buffer + dataset sampling (std-only).
//!
//! A FIFO [`ReplayBuffer`] of self-play [`Sample`]s with a hard capacity, uniform
//! random batch sampling, and optional left-right mirror augmentation. This is the
//! training-side counterpart to [`crate::sample`] (which defines the sample format)
//! and [`crate::selfgame`] (which produces samples): self-play appends games here,
//! the trainer draws minibatches out.
//!
//! ## The only symmetry: left-right reflection
//! Quoridor has exactly one board symmetry — reflection across the vertical center
//! line (`col -> 8 - col`). Top/bottom is NOT a symmetry (the two players' goal
//! rows differ) and neither is 180-degree rotation as a *data* transform (that is
//! the side-to-move canonicalization, already baked into the encoding). A
//! left-right reflection maps any legal position to another legal position with the
//! same side to move and the same winner, so its samples are free, fully-consistent
//! extra training data — provided the action vector and tensor are remapped
//! together. [`mirror_sample`] does exactly that, combining
//! [`crate::encode::mirror_state_into`] (tensor) and
//! [`crate::action::mirror_action`] (policy), and leaving `value`/`player`
//! untouched (both are reflection-invariant).
//!
//! ## std-only / ALWAYS compiled
//! Zero external deps; depends only on `Sample`, `Rng`, the action/encode mirror
//! helpers, and `std::collections::VecDeque`. It builds and unit-tests under plain
//! `cargo test` with no libtorch (the `nn` feature is irrelevant here). The flat
//! [`Batch`] layout (row-major `Vec`s) is shaped to drop straight into tch tensors
//! downstream without any further reshuffling.

use std::collections::VecDeque;

use crate::action::mirror_action;
use crate::encode::{mirror_state20_into, mirror_state_into, TENSOR_LEN20};
use crate::{Rng, Sample, ACTION_COUNT, TENSOR_LEN};

/// Mirror an encoded state of EITHER supported width: dispatches on the slice
/// length to [`mirror_state_into`] (16-plane) or [`mirror_state20_into`]
/// (20-plane). Any other length panics loudly — a corrupt tensor must never be
/// half-mirrored into the training stream.
#[inline]
fn mirror_state_dyn_into(src: &[f32], dst: &mut [f32]) {
    match src.len() {
        TENSOR_LEN => mirror_state_into(src, dst),
        TENSOR_LEN20 => mirror_state20_into(src, dst),
        n => panic!("mirror: unsupported tensor len {n} (want {TENSOR_LEN} or {TENSOR_LEN20})"),
    }
}

/// Left-right mirror of one training [`Sample`].
///
/// * `state` — reflected by [`mirror_state_into`] / [`mirror_state20_into`]
///   (plane-aware column flip, dispatched on the sample's plane count).
/// * `policy` — permuted by [`mirror_action`]: `out[mirror_action(a)] = in[a]`,
///   which also reads as `out[a] = in[mirror_action(a)]` since `mirror_action` is
///   self-inverse.
/// * `player` and `value` — copied verbatim: a left-right reflection preserves the
///   side to move and both goal rows, so it changes neither the winner nor the
///   distance-to-goal score.
///
/// Self-inverse: `mirror_sample(&mirror_sample(&s))` is field-for-field equal to
/// `s` (both the tensor mirror and the action permutation are involutions).
pub fn mirror_sample(s: &Sample) -> Sample {
    let mut state = vec![0.0f32; s.state.len()].into_boxed_slice();
    mirror_state_dyn_into(&s.state, &mut state);
    let mut policy = [0.0f32; ACTION_COUNT];
    for a in 0..ACTION_COUNT {
        policy[mirror_action(a)] = s.policy[a];
    }
    Sample {
        state,
        policy,
        player: s.player,
        value: s.value,
        // Mirror-invariant scalars (moves-left, race differential) copy through.
        aux: s.aux,
    }
}

/// A FIFO replay buffer with a hard capacity. The oldest sample is evicted first
/// once the buffer is full (a sliding window over the most recent
/// [`capacity`](Self::capacity) self-play examples — the AlphaZero standard).
pub struct ReplayBuffer {
    cap: usize,
    buf: VecDeque<Sample>,
}

impl ReplayBuffer {
    /// Create an empty buffer holding at most `capacity` samples. Panics if
    /// `capacity == 0` (a zero-capacity buffer can never be sampled).
    pub fn new(capacity: usize) -> Self {
        assert!(capacity > 0, "ReplayBuffer capacity must be > 0");
        ReplayBuffer {
            cap: capacity,
            buf: VecDeque::with_capacity(capacity),
        }
    }

    /// The configured maximum number of samples.
    #[inline]
    pub fn capacity(&self) -> usize {
        self.cap
    }

    /// The current number of buffered samples (`<= capacity`).
    #[inline]
    pub fn len(&self) -> usize {
        self.buf.len()
    }

    /// Whether the buffer currently holds no samples.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.buf.is_empty()
    }

    /// Drop all buffered samples (capacity unchanged).
    #[inline]
    pub fn clear(&mut self) {
        self.buf.clear();
    }

    /// Append one sample. When the buffer is at capacity the oldest sample (the
    /// front) is evicted first, so the newest sample is always retained.
    #[inline]
    pub fn push(&mut self, s: Sample) {
        if self.buf.len() == self.cap {
            self.buf.pop_front();
        }
        self.buf.push_back(s);
    }

    /// Append every sample from `it` (each via [`push`](Self::push), so FIFO
    /// eviction applies as the buffer fills).
    #[inline]
    pub fn extend<I: IntoIterator<Item = Sample>>(&mut self, it: I) {
        for s in it {
            self.push(s);
        }
    }

    /// Draw a uniform-with-replacement random minibatch of `batch_size` samples,
    /// flattened into a [`Batch`]. Each draw is independently mirrored with
    /// probability `mirror_prob` (clamped to `[0, 1]`; `0.0` never mirrors, `1.0`
    /// always mirrors; a non-finite `NaN` is treated as `0.0`). Panics if the
    /// buffer is empty.
    ///
    /// Sampling is with replacement (AlphaZero-standard), so the same buffered
    /// sample may appear multiple times in one batch — and may be mirrored in some
    /// draws and not others.
    pub fn sample_batch(&self, batch_size: usize, mirror_prob: f64, rng: &mut Rng) -> Batch {
        assert!(!self.is_empty(), "cannot sample from an empty ReplayBuffer");
        // Clamp into [0, 1]. `f64::clamp` does NOT sanitize NaN (NaN is neither
        // `< 0.0` nor `> 1.0`, so it passes through unchanged), so handle it
        // explicitly: a non-finite `mirror_prob` is treated as 0.0 (never mirror).
        let mp = if mirror_prob.is_nan() {
            0.0
        } else {
            mirror_prob.clamp(0.0, 1.0)
        };
        // Per-sample tensor stride is a run-level property (16 or 20 planes);
        // size the flat batch from the buffered data itself.
        let tensor_len = self.buf.front().map(|s| s.state.len()).unwrap_or(TENSOR_LEN);
        let mut states = Vec::with_capacity(batch_size * tensor_len);
        let mut policies = Vec::with_capacity(batch_size * ACTION_COUNT);
        let mut values = Vec::with_capacity(batch_size);
        let mut players = Vec::with_capacity(batch_size);
        let mut aux = Vec::with_capacity(batch_size * 2);
        let len = self.buf.len() as u32;
        for _ in 0..batch_size {
            let i = rng.below(len) as usize;
            let s = &self.buf[i];
            // Decide whether to mirror this draw. The middle branch maps the top
            // 53 bits of a u64 onto a uniform double in [0, 1).
            let mirror = if mp <= 0.0 {
                false
            } else if mp >= 1.0 {
                true
            } else {
                ((rng.next_u64() >> 11) as f64 / ((1u64 << 53) as f64)) < mp
            };
            if mirror {
                // Mirror STRAIGHT into the batch rows (no per-draw Sample
                // allocation on the hot path — same bytes as mirror_sample).
                let ss = states.len();
                states.resize(ss + s.state.len(), 0.0);
                mirror_state_dyn_into(&s.state, &mut states[ss..]);
                let ps = policies.len();
                policies.resize(ps + ACTION_COUNT, 0.0);
                for a in 0..ACTION_COUNT {
                    policies[ps + mirror_action(a)] = s.policy[a];
                }
                values.push(s.value);
                players.push(s.player);
                aux.extend_from_slice(&s.aux);
            } else {
                states.extend_from_slice(&s.state);
                policies.extend_from_slice(&s.policy);
                values.push(s.value);
                players.push(s.player);
                aux.extend_from_slice(&s.aux);
            }
        }
        Batch {
            size: batch_size,
            states,
            policies,
            values,
            players,
            aux,
        }
    }
}

/// A flattened training minibatch, row-major and ready to wrap as tch tensors.
///
/// Shapes (with `B == size`, `TL == planes * 81` — the run's tensor stride,
/// 1296 for 16-plane or 1620 for 20-plane samples):
/// * `states`   — `B * TL` (each sample's CHW tensor, contiguous),
/// * `policies` — `B * ACTION_COUNT`,
/// * `values`   — `B`,
/// * `players`  — `B`.
pub struct Batch {
    /// Number of samples in the batch.
    pub size: usize,
    /// Flattened encoded states, `size * planes * 81` f32.
    pub states: Vec<f32>,
    /// Flattened policy targets, `size * ACTION_COUNT` f32.
    pub policies: Vec<f32>,
    /// Per-sample value targets, `size` f32.
    pub values: Vec<f32>,
    /// Per-sample side to move, `size` u8.
    pub players: Vec<u8>,
    /// Flattened auxiliary targets, `size * 2` f32 (moves-left, final race
    /// differential) — regressed by the net's auxiliary heads.
    pub aux: Vec<f32>,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        encode, index_to_move, legal_mask, mirror_state, random_state, GameState, ACTION_COUNT,
        TENSOR_LEN,
    };

    /// Physical left-right reflection of a GameState (the ground-truth `R(s)`
    /// against which the mirror helpers are checked). `R` of a legal state is
    /// legal, by symmetry.
    fn reflect_state(s: &GameState) -> GameState {
        let mc = |c: u8| -> u8 { (c / 9) * 9 + (8 - c % 9) };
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
        r.walls_left = s.walls_left;
        r
    }

    /// A sample tagged with a distinct id in both `value` and `state[0]`, so FIFO
    /// eviction order can be verified.
    fn tagged(id: u8) -> Sample {
        let mut state = vec![0.0f32; TENSOR_LEN].into_boxed_slice();
        state[0] = id as f32;
        Sample {
            state,
            policy: [0.0f32; ACTION_COUNT],
            player: 0,
            value: id as f32,
            aux: [0.0; 2],
        }
    }

    /// A realistic searched sample: policy uniform over `s`'s legal actions, zero
    /// elsewhere.
    fn searched_sample(s: &GameState) -> Sample {
        let mask = legal_mask(s);
        let n = mask.iter().filter(|&&b| b).count().max(1);
        let p = 1.0 / n as f32;
        let pairs: Vec<(usize, f32)> =
            (0..ACTION_COUNT).filter(|&a| mask[a]).map(|a| (a, p)).collect();
        Sample::record(s, &pairs)
    }

    // --- Gate 1: buffer caps + FIFO eviction order ----------------------- //
    #[test]
    fn buffer_caps_and_evicts_fifo() {
        let mut b = ReplayBuffer::new(4);
        assert_eq!(b.capacity(), 4);
        assert!(b.is_empty());
        for id in 0..6u8 {
            b.push(tagged(id));
        }
        // Capped at 4: oldest two (0,1) evicted, newest four kept in FIFO order.
        assert_eq!(b.len(), 4);
        let ids: Vec<f32> = b.buf.iter().map(|s| s.value).collect();
        assert_eq!(ids, vec![2.0, 3.0, 4.0, 5.0]);
        assert_eq!(b.buf.front().unwrap().state[0], 2.0); // oldest survivor
        assert_eq!(b.buf.back().unwrap().state[0], 5.0); // newest
        b.clear();
        assert!(b.is_empty());
        assert_eq!(b.capacity(), 4);
    }

    #[test]
    fn extend_respects_capacity() {
        let mut b = ReplayBuffer::new(3);
        b.extend((0..5u8).map(tagged));
        assert_eq!(b.len(), 3);
        let ids: Vec<f32> = b.buf.iter().map(|s| s.value).collect();
        assert_eq!(ids, vec![2.0, 3.0, 4.0]);
    }

    // --- Gate 2: batch shapes -------------------------------------------- //
    #[test]
    fn batch_has_right_shapes() {
        let mut b = ReplayBuffer::new(16);
        b.extend((0..10u8).map(tagged));
        let mut rng = Rng::new(0xBEEF);
        let batch = b.sample_batch(7, 0.5, &mut rng);
        assert_eq!(batch.size, 7);
        assert_eq!(batch.states.len(), 7 * TENSOR_LEN);
        assert_eq!(batch.policies.len(), 7 * ACTION_COUNT);
        assert_eq!(batch.values.len(), 7);
        assert_eq!(batch.players.len(), 7);
    }

    #[test]
    #[should_panic]
    fn empty_buffer_sample_panics() {
        let b = ReplayBuffer::new(4);
        let mut rng = Rng::new(1);
        let _ = b.sample_batch(2, 0.0, &mut rng);
    }

    // --- Gate 3a: mirror_action is a self-inverse bijection -------------- //
    #[test]
    fn mirror_action_self_inverse_bijection() {
        let mut hit = [false; ACTION_COUNT];
        for a in 0..ACTION_COUNT {
            let m = mirror_action(a);
            assert!(m < ACTION_COUNT);
            assert!(!hit[m], "mirror_action not injective (collision at image {m})");
            hit[m] = true;
            assert_eq!(mirror_action(m), a, "mirror_action not self-inverse at {a}");
        }
        assert!(hit.iter().all(|&x| x), "mirror_action not surjective");
    }

    // --- Gate 3b: tensor + legality + move consistency vs reflected state // //
    #[test]
    fn mirror_consistent_with_reflected_state() {
        let mut rng = Rng::new(0xC0FFEE);
        let (mut saw_s0, mut saw_s1, mut saw_walls) = (false, false, false);
        for _ in 0..600 {
            let plies = rng.below(64);
            let s = random_state(&mut rng, plies);
            if s.side == 0 {
                saw_s0 = true;
            } else {
                saw_s1 = true;
            }
            if s.wall_h != 0 || s.wall_v != 0 {
                saw_walls = true;
            }
            let r = reflect_state(&s);

            // Tensor: M(encode(s)) == encode(R(s)).
            assert_eq!(
                mirror_state(&encode(&s)),
                encode(&r),
                "mirror_state_into != encode(reflected) for {s:?}"
            );

            // Legality: mirror_action applied to legal(s) reproduces legal(R(s)).
            let ms = legal_mask(&s);
            let mr = legal_mask(&r);
            let mut mapped = [false; ACTION_COUNT];
            for a in 0..ACTION_COUNT {
                if ms[a] {
                    mapped[mirror_action(a)] = true;
                }
            }
            assert_eq!(mapped, mr, "mirrored legal set != legal(reflected) for {s:?}");

            // Per-move: index_to_move(R(s), mirror_action(a)) is the physical
            // reflection of index_to_move(s, a).
            for (a, &legal) in ms.iter().enumerate() {
                if !legal {
                    continue;
                }
                let mv = index_to_move(&s, a).expect("legal action must reconstruct");
                let mv_r =
                    index_to_move(&r, mirror_action(a)).expect("mirrored legal action reconstructs");
                if mv.is_wall() {
                    assert!(mv_r.is_wall());
                    assert_eq!(mv_r.horiz(), mv.horiz(), "wall orientation changed");
                    assert_eq!(mv_r.slot(), mv.slot() ^ 7, "wall slot not reflected");
                } else {
                    assert!(!mv_r.is_wall());
                    let d = mv.dest();
                    let reflected = (d / 9) * 9 + (8 - d % 9);
                    assert_eq!(mv_r.dest(), reflected, "pawn dest not reflected");
                }
            }
        }
        assert!(saw_s0 && saw_s1, "coverage gap: need both sides to move");
        assert!(saw_walls, "coverage gap: need positions with walls");
    }

    // --- Gate 3c: mirror_sample round-trips; value/player invariant ------ //
    #[test]
    fn mirror_sample_round_trips() {
        let mut rng = Rng::new(0x5EED);
        for _ in 0..200 {
            let plies = rng.below(50);
            let s = random_state(&mut rng, plies);
            let sample = searched_sample(&s);
            let once = mirror_sample(&sample);
            let twice = mirror_sample(&once);
            // Applying the mirror twice is the identity in all four fields.
            assert_eq!(twice.state, sample.state, "state did not round-trip");
            assert_eq!(twice.policy, sample.policy, "policy did not round-trip");
            assert_eq!(twice.player, sample.player);
            assert_eq!(twice.value, sample.value);
            // A single mirror leaves value and player unchanged.
            assert_eq!(once.player, sample.player, "player changed under mirror");
            assert_eq!(once.value, sample.value, "value changed under mirror");
        }
    }

    // --- Gate 3d: mirrored sample's policy support == reflected legal set  //
    #[test]
    fn mirrored_sample_support_matches_reflected_legal() {
        let mut rng = Rng::new(0xDA7A);
        for _ in 0..200 {
            let plies = rng.below(50);
            let s = random_state(&mut rng, plies);
            let r = reflect_state(&s);
            let sample = searched_sample(&s); // support == legal(s) by construction
            let mirrored = mirror_sample(&sample);
            let mr = legal_mask(&r);
            for (a, &mr_legal) in mr.iter().enumerate() {
                let nz = mirrored.policy[a] != 0.0;
                // support(mirror) == mirror_action(support(original)).
                assert_eq!(nz, sample.policy[mirror_action(a)] != 0.0);
                // ... and that support sits exactly on the reflected legal set.
                assert_eq!(nz, mr_legal, "mirrored policy support != legal(reflected)");
            }
        }
    }

    // --- sample_batch mirror_prob extremes ------------------------------ //
    #[test]
    fn batch_mirror_prob_extremes() {
        let mut rng = Rng::new(0xF00D);
        let s = random_state(&mut rng, 18);
        let sample = searched_sample(&s);
        let mirrored = mirror_sample(&sample);
        let mut b = ReplayBuffer::new(1);
        b.push(sample.clone());

        // mirror_prob == 0: every draw is the original sample, verbatim.
        let b0 = b.sample_batch(3, 0.0, &mut rng);
        for k in 0..3 {
            assert_eq!(
                &b0.states[k * TENSOR_LEN..(k + 1) * TENSOR_LEN],
                &sample.state[..]
            );
            assert_eq!(
                &b0.policies[k * ACTION_COUNT..(k + 1) * ACTION_COUNT],
                &sample.policy[..]
            );
            assert_eq!(b0.values[k], sample.value);
            assert_eq!(b0.players[k], sample.player);
        }

        // mirror_prob == 1: every draw is the mirrored sample, verbatim.
        let b1 = b.sample_batch(3, 1.0, &mut rng);
        for k in 0..3 {
            assert_eq!(
                &b1.states[k * TENSOR_LEN..(k + 1) * TENSOR_LEN],
                &mirrored.state[..]
            );
            assert_eq!(
                &b1.policies[k * ACTION_COUNT..(k + 1) * ACTION_COUNT],
                &mirrored.policy[..]
            );
            assert_eq!(b1.values[k], sample.value);
            assert_eq!(b1.players[k], sample.player);
        }
    }

    // --- 20-plane samples: batch stride + in-place mirror path ------------ //
    #[test]
    fn batch_handles_20p_samples_and_mirror() {
        use crate::TENSOR_LEN20;
        let mut rng = Rng::new(0x20B1);
        let s = random_state(&mut rng, 22);
        let mask = legal_mask(&s);
        let n = mask.iter().filter(|&&b| b).count().max(1);
        let pairs: Vec<(usize, f32)> = (0..ACTION_COUNT)
            .filter(|&a| mask[a])
            .map(|a| (a, 1.0 / n as f32))
            .collect();
        let sample = Sample::record_planes(&s, &pairs, 20);
        assert_eq!(sample.planes(), 20);
        let mirrored = mirror_sample(&sample);
        // mirror_sample dispatches to the 20p mirror and stays an involution.
        let twice = mirror_sample(&mirrored);
        assert!(twice.state.iter().zip(sample.state.iter()).all(|(a, b)| a == b));

        let mut b = ReplayBuffer::new(1);
        b.push(sample.clone());
        // Unmirrored draws: 20p stride, verbatim rows.
        let b0 = b.sample_batch(2, 0.0, &mut rng);
        assert_eq!(b0.states.len(), 2 * TENSOR_LEN20);
        for k in 0..2 {
            assert_eq!(&b0.states[k * TENSOR_LEN20..(k + 1) * TENSOR_LEN20], &sample.state[..]);
        }
        // Mirrored draws: the in-place batch mirror must equal mirror_sample.
        let b1 = b.sample_batch(2, 1.0, &mut rng);
        for k in 0..2 {
            assert_eq!(
                &b1.states[k * TENSOR_LEN20..(k + 1) * TENSOR_LEN20],
                &mirrored.state[..]
            );
            assert_eq!(
                &b1.policies[k * ACTION_COUNT..(k + 1) * ACTION_COUNT],
                &mirrored.policy[..]
            );
        }
    }
}
