//! Rigorous, phase-stratified benchmark + hot-path breakdown for the quoridor
//! move generator. std-only.
//!
//! Run with: `cargo run --release --bin bench`
//!
//! What it does:
//!   1. Builds three position pools stratified by *walls placed on the board*:
//!        opening  (0-3 walls), midgame (4-10), endgame (11-20),
//!      via random self-play, recording every visited state into its bucket.
//!   2. Reports ns/call for the fully-legal `generate_all_moves` PER PHASE and
//!      overall, with avg branching, using black_box on inputs and on the
//!      returned move count, warm-up, multiple timed reps (min + median).
//!   3. Measures a hot-path time breakdown per phase:
//!        - pawn gen + fixed overhead  (isolated by zeroing walls_left so the
//!          wall generator early-returns; production movegen is NOT touched)
//!        - geometry enumeration       (the live branchless legal_h_mask/
//!          legal_v_mask + set-bit walk `gen_wall_moves` uses; skipped when the
//!          side is out of walls, matching the generator's early-return)
//!        - flood-fill                 (the EXACT set of `reaches` invocations
//!          the real generator performs, replayed and timed)
//!        - residual                   (DSU cycle tests + loop/push)
//!   4. Reports, per phase, what fraction of `generate_all_moves` calls invoke
//!      >=1 flood-fill, the avg flood-fills per call, and the avg flood
//!      iterations per call / per flood. These come from a SEPARATE analysis
//!      function that mirrors the generator's logic exactly (using the public
//!      cycle-skip predicate), so the timed hot path is unaffected.
//!   5. Keeps perft nodes/sec at depths 1..3.
//!
//! Why a mirror instead of in-tree counters: the production `generate_all_moves`
//! must stay branch-for-branch identical to what ships, so all instrumentation
//! lives here. The mirror reuses the crate's own public predicates
//! (`geo_ok_*`, `wall_skips_floodfill`, `reaches`, `flood_step`) so its flood
//! set is identical to the generator's, not an approximation.

use std::hint::black_box;
use std::time::Instant;

use quoridor::bitboard::flood_step;
use quoridor::movegen::{geo_ok_h, geo_ok_v, legal_h_mask, legal_v_mask, wall_skips_floodfill};
use quoridor::{
    generate_all_moves, generate_pseudo, perft, reaches, GameState, Move, MoveBuf, Rng, GOAL,
    HMASK, VMASK,
};

const PHASES: [&str; 3] = ["opening (0-3 walls)", "midgame (4-10)", "endgame (11-20)"];
const WANT_PER_PHASE: usize = 1200;
const TIMED_REPS: usize = 7;
const TARGET_CALLS: u64 = 4_000_000;

fn main() {
    println!("quoridor move-generator benchmark (std-only, target-cpu=native)");
    println!("phase-stratified, black_box-guarded, mirror-instrumented\n");

    let mut rng = Rng::new(0x1234_5678_9ABC_DEF0);
    let pools = build_pools(&mut rng);

    println!("== position pools ==");
    for p in 0..3 {
        println!("  {:<20} {} positions", PHASES[p], pools[p].len());
    }
    println!();

    // Per-phase throughput + breakdown.
    let mut overall: Vec<GameState> = Vec::new();
    let mut phase_total_ns = [0f64; 3];
    let mut phase_flood_ns = [0f64; 3];
    let mut phase_pseudo_ns = [0f64; 3];
    for p in 0..3 {
        if pools[p].is_empty() {
            println!("== {} == (empty pool, skipped)\n", PHASES[p]);
            continue;
        }
        let (total_ns, flood_ns, pseudo_ns) = bench_phase(PHASES[p], &pools[p]);
        phase_total_ns[p] = total_ns;
        phase_flood_ns[p] = flood_ns;
        phase_pseudo_ns[p] = pseudo_ns;
        overall.extend_from_slice(&pools[p]);
    }

    // Overall (union of all pools).
    if !overall.is_empty() {
        println!("==================== OVERALL (all phases) ====================");
        let (ns_min, ns_med, sink) = time_movegen(&overall);
        let (pseudo_min, pseudo_med, psink) = time_pseudo(&overall);
        black_box(psink);
        let avg_branch = avg_branching(&overall);
        let (jobs, _) = collect_flood_jobs(&overall);
        let flood_ns_per_call = if jobs.is_empty() {
            0.0
        } else {
            time_jobs(&jobs) / overall.len() as f64
        };
        let stats = flood_stats(&overall);
        let speedup = if pseudo_min > 0.0 { ns_min / pseudo_min } else { 0.0 };
        println!("  positions          : {}", overall.len());
        println!("  avg branching      : {avg_branch:.2} moves/call");
        println!("  ns/call  (min)     : {ns_min:.1}");
        println!("  ns/call  (median)  : {ns_med:.1}");
        println!("  pseudo ns/call(min): {pseudo_min:.1}");
        println!("  pseudo ns/call(med): {pseudo_med:.1}");
        println!("  full/pseudo speedup: {speedup:.2}x");
        println!("  flood-fill ns/call : {flood_ns_per_call:.1}  ({:.0}% of min)",
            100.0 * flood_ns_per_call / ns_min);
        println!("  calls w/ >=1 flood : {:.1}%", 100.0 * stats.frac_with_flood());
        println!("  avg floods/call    : {:.2}", stats.avg_floods());
        println!("  avg flood iters/cl : {:.2}", stats.avg_iters());
        black_box(sink);
        println!();
    }

    // Compact cross-phase summary table.
    println!("== summary: ns/call by phase (min) ==");
    println!(
        "  {:<22} {:>10} {:>10} {:>9} {:>12} {:>9}",
        "phase", "full ns", "pseudo ns", "speedup", "flood ns", "flood %"
    );
    for p in 0..3 {
        if pools[p].is_empty() {
            continue;
        }
        let pct = if phase_total_ns[p] > 0.0 {
            100.0 * phase_flood_ns[p] / phase_total_ns[p]
        } else {
            0.0
        };
        let speedup = if phase_pseudo_ns[p] > 0.0 {
            phase_total_ns[p] / phase_pseudo_ns[p]
        } else {
            0.0
        };
        println!(
            "  {:<22} {:>10.1} {:>10.1} {:>8.2}x {:>12.1} {:>8.0}%",
            PHASES[p], phase_total_ns[p], phase_pseudo_ns[p], speedup, phase_flood_ns[p], pct
        );
    }
    println!();

    bench_perft();
}

// ---------------------------------------------------------------------------
// Pool construction
// ---------------------------------------------------------------------------

#[inline]
fn walls_placed(s: &GameState) -> u32 {
    s.wall_h.count_ones() + s.wall_v.count_ones()
}

#[inline]
fn phase_of(w: u32) -> Option<usize> {
    match w {
        0..=3 => Some(0),
        4..=10 => Some(1),
        11..=20 => Some(2),
        _ => None,
    }
}

/// Random self-play recorder: every visited (non-terminal) state is filed into
/// its wall-count bucket until each bucket is full. One long game crosses many
/// wall counts, so this fills all three phases. A stride decorrelates samples.
fn build_pools(rng: &mut Rng) -> [Vec<GameState>; 3] {
    let mut pools: [Vec<GameState>; 3] = [
        Vec::with_capacity(WANT_PER_PHASE),
        Vec::with_capacity(WANT_PER_PHASE),
        Vec::with_capacity(WANT_PER_PHASE),
    ];
    let mut buf = MoveBuf::new();
    let mut games = 0u32;
    let mut ply_counter = 0u32;
    const MAX_GAMES: u32 = 200_000;

    while pools.iter().any(|p| p.len() < WANT_PER_PHASE) && games < MAX_GAMES {
        games += 1;
        let mut s = GameState::start();
        // Cap plies so an unlucky non-terminating game can't spin forever.
        for _ in 0..160u32 {
            if s.is_terminal() {
                break;
            }
            generate_all_moves(&s, &mut buf);
            if buf.len == 0 {
                break;
            }
            ply_counter = ply_counter.wrapping_add(1);
            if let Some(ph) = phase_of(walls_placed(&s)) {
                // stride-3 sampling to reduce consecutive-state correlation
                if pools[ph].len() < WANT_PER_PHASE && ply_counter % 3 == 0 {
                    pools[ph].push(s);
                }
            }
            let m: Move = buf.buf[rng.below(buf.len as u32) as usize];
            s.make_move(m);
        }
    }
    pools
}

#[inline]
fn avg_branching(states: &[GameState]) -> f64 {
    let mut buf = MoveBuf::new();
    let mut total = 0u64;
    for s in states {
        generate_all_moves(s, &mut buf);
        total += buf.len as u64;
    }
    total as f64 / states.len() as f64
}

// ---------------------------------------------------------------------------
// Timing primitives
// ---------------------------------------------------------------------------

/// Time `generate_all_moves` over `states`. Warm-up, then TIMED_REPS reps each
/// running enough passes to reach ~TARGET_CALLS calls. black_box guards the
/// input state and the returned move count so nothing is elided. Returns
/// (min ns/call, median ns/call, sink).
fn time_movegen(states: &[GameState]) -> (f64, f64, u64) {
    let mut buf = MoveBuf::new();
    // Warm up (also primes caches / branch predictors).
    let mut sink = 0u64;
    for _ in 0..2 {
        for s in states {
            generate_all_moves(black_box(s), &mut buf);
            sink = sink.wrapping_add(black_box(buf.len as u64));
        }
    }

    let passes = (TARGET_CALLS / states.len() as u64).max(1);
    let calls = passes * states.len() as u64;
    let mut samples = [0f64; TIMED_REPS];
    for sample in samples.iter_mut() {
        let t = Instant::now();
        for _ in 0..passes {
            for s in states {
                generate_all_moves(black_box(s), &mut buf);
                sink = sink.wrapping_add(black_box(buf.len as u64));
            }
        }
        let e = t.elapsed();
        *sample = e.as_nanos() as f64 / calls as f64;
    }
    black_box(sink);
    (min(&samples), median(&samples), sink)
}

/// Time the *pseudo-legal* generator `generate_pseudo` (pawn moves + all
/// geometrically-legal walls, no DSU build, no flood). Same harness as
/// `time_movegen`: warm-up, TIMED_REPS timed reps, black_box on input + count.
/// Returns (min ns/call, median ns/call, sink).
fn time_pseudo(states: &[GameState]) -> (f64, f64, u64) {
    let mut buf = MoveBuf::new();
    let mut sink = 0u64;
    for _ in 0..2 {
        for s in states {
            generate_pseudo(black_box(s), &mut buf);
            sink = sink.wrapping_add(black_box(buf.len as u64));
        }
    }

    let passes = (TARGET_CALLS / states.len() as u64).max(1);
    let calls = passes * states.len() as u64;
    let mut samples = [0f64; TIMED_REPS];
    for sample in samples.iter_mut() {
        let t = Instant::now();
        for _ in 0..passes {
            for s in states {
                generate_pseudo(black_box(s), &mut buf);
                sink = sink.wrapping_add(black_box(buf.len as u64));
            }
        }
        let e = t.elapsed();
        *sample = e.as_nanos() as f64 / calls as f64;
    }
    black_box(sink);
    (min(&samples), median(&samples), sink)
}

/// One reaches-job exactly as `paths_ok` would issue it.
type FloodJob = (u128, u128, u128, u128); // (start, goal, hblock, vblock)

/// Reproduce the *exact* set of `reaches` calls the real generator performs over
/// `states`, honouring the short-circuit (pawn 1's flood only runs if pawn 0's
/// reaches). Also returns total flood iterations for cross-check.
fn collect_flood_jobs(states: &[GameState]) -> (Vec<FloodJob>, u64) {
    let mut jobs = Vec::new();
    let mut iters = 0u64;
    for s in states {
        if s.walls_left[s.side as usize] == 0 {
            continue;
        }
        for slot in 0..64usize {
            if geo_ok_h(slot, s.wall_h, s.wall_v) && !wall_skips_floodfill(s, slot, true) {
                let hb = s.hblock | HMASK[slot];
                let vb = s.vblock;
                let (ok0, it0) = reaches_count(s.pawn_bb(0), GOAL[0], hb, vb);
                iters += it0 as u64;
                jobs.push((s.pawn_bb(0), GOAL[0], hb, vb));
                if ok0 {
                    let (_ok1, it1) = reaches_count(s.pawn_bb(1), GOAL[1], hb, vb);
                    iters += it1 as u64;
                    jobs.push((s.pawn_bb(1), GOAL[1], hb, vb));
                }
            }
        }
        for slot in 0..64usize {
            if geo_ok_v(slot, s.wall_h, s.wall_v) && !wall_skips_floodfill(s, slot, false) {
                let hb = s.hblock;
                let vb = s.vblock | VMASK[slot];
                let (ok0, it0) = reaches_count(s.pawn_bb(0), GOAL[0], hb, vb);
                iters += it0 as u64;
                jobs.push((s.pawn_bb(0), GOAL[0], hb, vb));
                if ok0 {
                    let (_ok1, it1) = reaches_count(s.pawn_bb(1), GOAL[1], hb, vb);
                    iters += it1 as u64;
                    jobs.push((s.pawn_bb(1), GOAL[1], hb, vb));
                }
            }
        }
    }
    (jobs, iters)
}

/// Time replaying every flood job once; returns ns for a single full pass over
/// `jobs` (i.e. all floods one pool generation triggers). black_box guards the
/// result so the early-out flood is not optimised away.
fn time_jobs(jobs: &[FloodJob]) -> f64 {
    // warm up
    let mut sink = 0u64;
    for &(s, g, h, v) in jobs {
        sink ^= black_box(reaches(black_box(s), g, h, v)) as u64;
    }
    // Enough passes to time a meaningful interval.
    let passes = (3_000_000u64 / jobs.len().max(1) as u64).max(20);
    let mut best = f64::MAX;
    for _ in 0..TIMED_REPS {
        let t = Instant::now();
        for _ in 0..passes {
            for &(s, g, h, v) in jobs {
                sink ^= black_box(reaches(black_box(s), g, h, v)) as u64;
            }
        }
        let e = t.elapsed();
        let ns = e.as_nanos() as f64 / passes as f64;
        if ns < best {
            best = ns;
        }
    }
    black_box(sink);
    best
}

/// Time the live geometric wall enumeration exactly as `gen_wall_moves` performs
/// it: compute `legal_h_mask`/`legal_v_mask` and walk the set bits via
/// `trailing_zeros`. Faithful to production, it skips states whose side is out of
/// walls (where `gen_wall_moves` early-returns and does no geometry work), so the
/// per-call average matches the real generator instead of the superseded
/// per-slot `geo_ok` scan.
#[inline]
fn enumerate_geo(s: &GameState, acc: &mut u64) {
    if s.walls_left[s.side as usize] == 0 {
        return;
    }
    let mut m = legal_h_mask(s.wall_h, s.wall_v);
    while m != 0 {
        *acc ^= m.trailing_zeros() as u64;
        m &= m - 1;
    }
    let mut m = legal_v_mask(s.wall_h, s.wall_v);
    while m != 0 {
        *acc ^= m.trailing_zeros() as u64;
        m &= m - 1;
    }
}

fn time_geo(states: &[GameState]) -> f64 {
    let mut acc = 0u64;
    for s in states {
        enumerate_geo(s, &mut acc); // warm up
    }
    let passes = (TARGET_CALLS / states.len() as u64).max(1);
    let mut best = f64::MAX;
    for _ in 0..TIMED_REPS {
        let t = Instant::now();
        for _ in 0..passes {
            for s in states {
                enumerate_geo(black_box(s), &mut acc);
                acc = acc.wrapping_add(black_box(acc));
            }
        }
        let e = t.elapsed();
        let ns = e.as_nanos() as f64 / (passes * states.len() as u64) as f64;
        if ns < best {
            best = ns;
        }
    }
    black_box(acc);
    best
}

// ---------------------------------------------------------------------------
// Mirror instrumentation (counters; never touches production movegen)
// ---------------------------------------------------------------------------

/// `reaches`, but returning the flood-iteration count (number of `flood_step`
/// applications) alongside the boolean. Same early-out structure as the crate's
/// `reaches`, so iteration counts match the real generator.
#[inline]
fn reaches_count(start: u128, goal: u128, hblock: u128, vblock: u128) -> (bool, u32) {
    let mut f = start;
    let mut it = 0u32;
    loop {
        if f & goal != 0 {
            return (true, it);
        }
        let nf = flood_step(f, hblock, vblock);
        it += 1;
        if nf == f {
            return (false, it);
        }
        f = nf;
    }
}

struct FloodStats {
    calls: u64,
    calls_with_flood: u64,
    floods: u64,
    iters: u64,
}

impl FloodStats {
    fn frac_with_flood(&self) -> f64 {
        self.calls_with_flood as f64 / self.calls as f64
    }
    fn avg_floods(&self) -> f64 {
        self.floods as f64 / self.calls as f64
    }
    fn avg_iters(&self) -> f64 {
        self.iters as f64 / self.calls as f64
    }
    fn iters_per_flood(&self) -> f64 {
        if self.floods == 0 {
            0.0
        } else {
            self.iters as f64 / self.floods as f64
        }
    }
}

/// Mirror the generator's wall-legality control flow exactly and count flood
/// activity per `generate_all_moves` call.
fn flood_stats(states: &[GameState]) -> FloodStats {
    let mut st = FloodStats {
        calls: 0,
        calls_with_flood: 0,
        floods: 0,
        iters: 0,
    };
    for s in states {
        st.calls += 1;
        let mut floods = 0u64;
        let mut iters = 0u64;
        if s.walls_left[s.side as usize] > 0 {
            for slot in 0..64usize {
                if geo_ok_h(slot, s.wall_h, s.wall_v) && !wall_skips_floodfill(s, slot, true) {
                    let hb = s.hblock | HMASK[slot];
                    let vb = s.vblock;
                    let (ok0, it0) = reaches_count(s.pawn_bb(0), GOAL[0], hb, vb);
                    floods += 1;
                    iters += it0 as u64;
                    if ok0 {
                        let (_ok1, it1) = reaches_count(s.pawn_bb(1), GOAL[1], hb, vb);
                        floods += 1;
                        iters += it1 as u64;
                    }
                }
            }
            for slot in 0..64usize {
                if geo_ok_v(slot, s.wall_h, s.wall_v) && !wall_skips_floodfill(s, slot, false) {
                    let hb = s.hblock;
                    let vb = s.vblock | VMASK[slot];
                    let (ok0, it0) = reaches_count(s.pawn_bb(0), GOAL[0], hb, vb);
                    floods += 1;
                    iters += it0 as u64;
                    if ok0 {
                        let (_ok1, it1) = reaches_count(s.pawn_bb(1), GOAL[1], hb, vb);
                        floods += 1;
                        iters += it1 as u64;
                    }
                }
            }
        }
        if floods > 0 {
            st.calls_with_flood += 1;
        }
        st.floods += floods;
        st.iters += iters;
    }
    st
}

// ---------------------------------------------------------------------------
// Per-phase driver
// ---------------------------------------------------------------------------

/// Returns (total ns/call (min), flood ns/call, pseudo ns/call (min)).
fn bench_phase(name: &str, states: &[GameState]) -> (f64, f64, f64) {
    println!("==================== {name} ====================");

    let avg_branch = avg_branching(states);
    let (ns_min, ns_med, sink) = time_movegen(states);
    black_box(sink);

    // Pseudo-legal generator (no DSU, no flood): the true ceiling for search.
    let (pseudo_min, pseudo_med, psink2) = time_pseudo(states);
    black_box(psink2);

    // pawn gen + fixed overhead: zero walls_left so gen_wall_moves early-returns.
    let pawn_states: Vec<GameState> = states
        .iter()
        .map(|s| {
            let mut c = *s;
            c.walls_left = [0, 0];
            c
        })
        .collect();
    let (pawn_ns, _pawn_med, psink) = time_movegen(&pawn_states);
    black_box(psink);

    // geometry enumeration: the live branchless legal-mask + set-bit walk.
    let geo_ns = time_geo(states);

    // flood-fill: exact replay of the generator's reaches set.
    let (jobs, total_iters) = collect_flood_jobs(states);
    let flood_ns = if jobs.is_empty() {
        0.0
    } else {
        time_jobs(&jobs) / states.len() as f64
    };

    let residual = (ns_min - pawn_ns - geo_ns - flood_ns).max(0.0);

    let stats = flood_stats(states);

    let speedup = if pseudo_min > 0.0 { ns_min / pseudo_min } else { 0.0 };
    println!("  positions          : {}", states.len());
    println!("  avg branching      : {avg_branch:.2} moves/call");
    println!("  ns/call (min)      : {ns_min:.1}");
    println!("  ns/call (median)   : {ns_med:.1}");
    println!("  pseudo ns/call(min): {pseudo_min:.1}");
    println!("  pseudo ns/call(med): {pseudo_med:.1}");
    println!("  full/pseudo speedup: {speedup:.2}x");
    println!();
    println!("  -- time breakdown (ns/call, min-based) --");
    println!(
        "    pawn gen + ovhd  : {pawn_ns:>7.1}  ({:>4.0}%)",
        pct(pawn_ns, ns_min)
    );
    println!(
        "    geo enumerate    : {geo_ns:>7.1}  ({:>4.0}%)",
        pct(geo_ns, ns_min)
    );
    println!(
        "    flood-fill       : {flood_ns:>7.1}  ({:>4.0}%)",
        pct(flood_ns, ns_min)
    );
    println!(
        "    residual(DSU+cyc): {residual:>7.1}  ({:>4.0}%)",
        pct(residual, ns_min)
    );
    println!();
    println!("  -- flood statistics (mirror) --");
    println!("    calls w/ >=1 flood : {:.1}%", 100.0 * stats.frac_with_flood());
    println!("    avg floods / call  : {:.2}", stats.avg_floods());
    println!("    avg iters  / call  : {:.2}", stats.avg_iters());
    println!("    avg iters  / flood : {:.2}", stats.iters_per_flood());
    println!("    total flood iters  : {total_iters} (over pool)");
    println!();

    (ns_min, flood_ns, pseudo_min)
}

#[inline]
fn pct(part: f64, whole: f64) -> f64 {
    if whole <= 0.0 {
        0.0
    } else {
        100.0 * part / whole
    }
}

fn min(xs: &[f64]) -> f64 {
    xs.iter().copied().fold(f64::MAX, f64::min)
}

fn median(xs: &[f64]) -> f64 {
    let mut v: Vec<f64> = xs.to_vec();
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let n = v.len();
    if n % 2 == 1 {
        v[n / 2]
    } else {
        0.5 * (v[n / 2 - 1] + v[n / 2])
    }
}

// ---------------------------------------------------------------------------
// perft
// ---------------------------------------------------------------------------

fn bench_perft() {
    println!("== perft nodes/sec ==");
    for depth in [1u32, 2, 3] {
        // warm up
        let mut w = GameState::start();
        black_box(perft(&mut w, depth));

        let mut best = f64::MAX;
        let mut nodes = 0u64;
        for _ in 0..5 {
            let mut s = GameState::start();
            let t = Instant::now();
            nodes = perft(&mut s, depth);
            let e = t.elapsed().as_secs_f64();
            if e < best {
                best = e;
            }
            black_box(nodes);
        }
        let nps = nodes as f64 / best;
        println!(
            "  perft({depth}) = {nodes:>12}   {:>8.3} ms   {:.2} M nodes/sec",
            best * 1e3,
            nps / 1e6
        );
    }
}
