//! Dump ground-truth mirror pairs for validating a NON-RUST reimplementation of
//! the training-side mirror augmentation (e.g. the Python DDP pretrainer).
//!
//! Reads the first shard dir under QUORIDOR_CORPUS (or the dir given as argv[1]),
//! takes up to QUORIDOR_N samples (default 256), mirrors each via the canonical
//! [`quoridor::mirror_sample`], and writes four back-to-back f32-LE arrays to
//! QUORIDOR_OUT (default runs/pretrain/mirror_pairs.bin):
//!   states    N x TENSOR_LEN      (originals)
//!   mstates   N x TENSOR_LEN      (mirrored)
//!   policies  N x ACTION_COUNT    (originals)
//!   mpolicies N x ACTION_COUNT    (mirrored)
//! A one-line header "N TENSOR_LEN ACTION_COUNT\n" is written to stdout for the
//! consumer to parse. std-only; no tch.

use quoridor::{mirror_sample, read_samples, ACTION_COUNT, TENSOR_LEN};
use std::io::Write;

fn main() {
    let corpus = std::env::args().nth(1).unwrap_or_else(|| {
        std::env::var("QUORIDOR_CORPUS").unwrap_or_else(|_| "runs/corpus_v2".into())
    });
    let n_want: usize = std::env::var("QUORIDOR_N")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(256);
    let out = std::env::var("QUORIDOR_OUT")
        .unwrap_or_else(|_| "runs/pretrain/mirror_pairs.bin".into());

    // First shard dir with samples (sorted for determinism).
    let mut dirs: Vec<_> = std::fs::read_dir(&corpus)
        .expect("corpus dir")
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| p.join("selfplay_states.bin").exists())
        .collect();
    dirs.sort();
    let mut samples = Vec::new();
    for d in &dirs {
        if samples.len() >= n_want {
            break;
        }
        if let Ok(mut s) = read_samples(d, "selfplay") {
            samples.append(&mut s);
        }
    }
    samples.truncate(n_want);
    assert!(!samples.is_empty(), "no samples found under {corpus}");
    // The stdout header advertises a fixed 16-plane stride; refuse 20p shards
    // rather than mislabeling them for the Python consumer.
    assert!(
        samples.iter().all(|s| s.state.len() == TENSOR_LEN),
        "dump_mirror only supports 16-plane corpora (got a 20p shard)"
    );

    let n = samples.len();
    let mut buf: Vec<u8> = Vec::with_capacity(n * (TENSOR_LEN + ACTION_COUNT) * 2 * 4);
    let push = |buf: &mut Vec<u8>, xs: &[f32]| {
        for x in xs {
            buf.extend_from_slice(&x.to_le_bytes());
        }
    };
    let mirrored: Vec<_> = samples.iter().map(mirror_sample).collect();
    for s in &samples {
        push(&mut buf, &s.state);
    }
    for m in &mirrored {
        push(&mut buf, &m.state);
    }
    for s in &samples {
        push(&mut buf, &s.policy);
    }
    for m in &mirrored {
        push(&mut buf, &m.policy);
    }
    std::fs::write(&out, &buf).expect("write dump");
    let mut so = std::io::stdout();
    writeln!(so, "{n} {TENSOR_LEN} {ACTION_COUNT}").unwrap();
    eprintln!("dumped {n} mirror pairs -> {out}");
}
