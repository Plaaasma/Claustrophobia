//! `planes_gauntlet` — 16-plane vs 20-plane probe-net match (`--features nn`).
//!
//! Loads the two traced probe nets (probe16.pt / probe20.pt), wraps each in a
//! closure BatchEvaluator using ITS OWN encoding (16-plane `encode_into` vs
//! 20-plane `encode20_into`), and plays color-swapped pairs over seeded
//! random opening prefixes at equal sims (equal-time to within the ~3-5%
//! encode/stem overhead — noted, accepted). Decides the planes adoption for
//! distill gen3. Throwaway harness: production evaluators stay untouched.
//!
//! CLI: --games N (default 30) --sims S (default 512)
//! Env: QUORIDOR_P16 / QUORIDOR_P20 checkpoint overrides, QUORIDOR_DEVICE.

use std::env;

use quoridor::mcts::{run_mcts_batched, BatchedConfig, BatchEvaluator, DEFAULT_C_PUCT};
use quoridor::{
    encode20_into, encode_into, generate_all_moves, index_to_move, legal_mask_into,
    load_opening_book, opening_starts, GameState, MoveBuf, Rng, ACTION_COUNT, TENSOR_LEN,
    TENSOR_LEN20,
};
use tch::{CModule, Device, Kind, Tensor};

const PLY_CAP: u32 = 200;

fn main() {
    // Tuple-returning traced modules need IValue plumbing; do it in main-scope
    // helper instead of the trait (see eval_pair).
    let args: Vec<String> = env::args().collect();
    let get = |flag: &str| -> Option<String> {
        args.iter().position(|a| a == flag).and_then(|i| args.get(i + 1).cloned())
    };
    let games: u32 = get("--games").and_then(|v| v.parse().ok()).unwrap_or(30);
    let sims: u32 = get("--sims").and_then(|v| v.parse().ok()).unwrap_or(512);
    let p16 = env::var("QUORIDOR_P16").unwrap_or_else(|_| "runs/pretrain/probe16.pt".into());
    let p20 = env::var("QUORIDOR_P20").unwrap_or_else(|_| "runs/pretrain/probe20.pt".into());

    let e16 = EvalWrap::load(&p16, 16);
    let e20 = EvalWrap::load(&p20, 20);

    // OPENINGS. The legacy prefix was 6 UNIFORM draws over the legal move set;
    // at the start position 128 of 131 legal moves are wall placements, so
    // P(a prefix ply is a pawn move) = 0.023 and 90.7% of all games began from a
    // position with SIX randomly scattered walls and both pawns still on their
    // start squares (walls_left 7/7). That distribution shares essentially
    // nothing with production play or with the trainer gate's book, which
    // makes this harness unusable as a cross-check on a gate reading
    // (audit_aug11 F5). QUORIDOR_BOOK selects real opening lines; the legacy
    // random prefix is still reachable by leaving it unset.
    let starts: Vec<GameState> = env::var("QUORIDOR_BOOK")
        .ok()
        .filter(|b| !b.is_empty())
        .and_then(|b| match load_opening_book(&b) {
            Ok(book) => Some(opening_starts(&book)),
            Err(e) => {
                eprintln!("planes_gauntlet: book load FAILED ({b}): {e} — random prefixes");
                None
            }
        })
        .unwrap_or_default();
    println!(
        "planes_gauntlet: {p16} (16p) vs {p20} (20p), {games} games @ {sims} sims, openings={}",
        if starts.is_empty() {
            "RANDOM-6PLY (wall-heavy; see QUORIDOR_BOOK)".to_string()
        } else {
            format!("book({})", starts.len())
        }
    );

    let (mut w20, mut w16, mut draws) = (0u32, 0u32, 0u32);
    for g in 0..games {
        let p20_is_p0 = g % 2 == 0;
        let pair = g / 2;
        let mut rng = Rng::new(0x9A0_71E7 + pair as u64 * 8837);
        let mut state = GameState::start();
        if starts.is_empty() {
            let mut buf = MoveBuf::new();
            for _ in 0..6 {
                if state.is_terminal() {
                    break;
                }
                buf.clear();
                generate_all_moves(&state, &mut buf);
                let mv = buf.as_slice()[rng.below(buf.as_slice().len() as u32) as usize];
                state.make_move(mv);
            }
        } else {
            // Both games of a pair share one opening (color-swapped), and the
            // pick is a pure function of `pair` — replayable from --games alone.
            state = starts[(pair as usize) % starts.len()];
        }
        let mut plies = 0u32;
        let winner: Option<u8> = loop {
            if state.is_terminal() {
                break Some(state.side ^ 1);
            }
            if plies >= PLY_CAP {
                break None;
            }
            let p20_turn = (state.side == 0) == p20_is_p0;
            // fpu_reduction MUST match the production search. The default
            // (NaN = legacy Q=0 for unvisited children) is the setting that
            // produced the measured "1 sim beats 8 sims" inversion and that
            // webserve.rs:692 overrides to 0.2 for exactly that reason; a
            // gauntlet run under the broken FPU is not a check on anything the
            // gate or the webapp does.
            let mut bcfg = BatchedConfig::sequential();
            bcfg.fpu_reduction = 0.2;
            let action = if p20_turn {
                run_mcts_batched(state, &e20, sims, DEFAULT_C_PUCT, bcfg).best_action
            } else {
                run_mcts_batched(state, &e16, sims, DEFAULT_C_PUCT, bcfg).best_action
            };
            let mv = index_to_move(&state, action).expect("legal");
            state.make_move(mv);
            plies += 1;
        };
        let p20_side = if p20_is_p0 { 0u8 } else { 1u8 };
        match winner {
            Some(w) if w == p20_side => { w20 += 1; println!("game {g}: 20p wins in {plies}"); }
            Some(_) => { w16 += 1; println!("game {g}: 16p wins in {plies}"); }
            None => { draws += 1; println!("game {g}: draw"); }
        }
    }
    println!("result: 20-plane {w20} - {w16} 16-plane - draws {draws}");
}

/// IValue-based evaluator for tuple-returning traced nets.
struct EvalWrap {
    module: CModule,
    device: Device,
    tensor_len: usize,
    planes: i64,
}

impl EvalWrap {
    fn load(path: &str, planes: i64) -> Self {
        let device = if tch::Cuda::is_available() { Device::Cuda(0) } else { Device::Cpu };
        let mut module = CModule::load_on_device(path, device).expect("load traced net");
        module.set_eval();
        EvalWrap {
            module,
            device,
            tensor_len: if planes == 20 { TENSOR_LEN20 } else { TENSOR_LEN },
            planes,
        }
    }
}

impl BatchEvaluator for EvalWrap {
    fn evaluate_batch(&self, states: &[GameState]) -> Vec<(Vec<(usize, f32)>, f32)> {
        use tch::IValue;
        let n = states.len();
        let mut host = vec![0.0f32; n * self.tensor_len];
        for (k, s) in states.iter().enumerate() {
            let row = &mut host[k * self.tensor_len..(k + 1) * self.tensor_len];
            if self.planes == 20 {
                encode20_into(s, row);
            } else {
                encode_into(s, row);
            }
        }
        let x = Tensor::from_slice(&host)
            .view([n as i64, self.planes, 9, 9])
            .to_device(self.device);
        let out = tch::no_grad(|| {
            self.module.forward_is(&[IValue::Tensor(x)]).expect("forward")
        });
        let (pol, val) = match out {
            IValue::Tuple(mut t) => {
                let v = match t.remove(1) {
                    IValue::Tensor(v) => v,
                    _ => panic!("value not a tensor"),
                };
                let p = match t.remove(0) {
                    IValue::Tensor(p) => p,
                    _ => panic!("policy not a tensor"),
                };
                (p, v)
            }
            _ => panic!("expected tuple output"),
        };
        let pol: Vec<f32> = Vec::<f32>::try_from(pol.to_device(Device::Cpu).to_kind(Kind::Float).flatten(0, -1)).unwrap();
        let val: Vec<f32> = Vec::<f32>::try_from(val.to_device(Device::Cpu).to_kind(Kind::Float).flatten(0, -1)).unwrap();
        let mut res = Vec::with_capacity(n);
        let mut mask = [false; ACTION_COUNT];
        for (k, s) in states.iter().enumerate() {
            legal_mask_into(s, &mut mask);
            let logits = &pol[k * ACTION_COUNT..(k + 1) * ACTION_COUNT];
            // stable softmax over legal actions
            let mut mx = f32::NEG_INFINITY;
            for a in 0..ACTION_COUNT {
                if mask[a] && logits[a] > mx {
                    mx = logits[a];
                }
            }
            let mut pairs = Vec::new();
            let mut sum = 0.0f32;
            for a in 0..ACTION_COUNT {
                if mask[a] {
                    let e = (logits[a] - mx).exp();
                    pairs.push((a, e));
                    sum += e;
                }
            }
            for p in pairs.iter_mut() {
                p.1 /= sum.max(1e-12);
            }
            res.push((pairs, val[k]));
        }
        res
    }
}
