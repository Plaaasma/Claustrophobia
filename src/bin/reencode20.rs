//! `reencode20` — one-shot corpus re-encoder: v2 shards (16-plane states) ->
//! v20 shards (20-plane wall-saliency states), for the planes probe and, if
//! the probe wins, distill gen3. std-only.
//!
//! Reconstruction: a Sample stores the CANONICAL 16-plane tensor + the mover
//! (players.bin). Pawns/walls/inventories are exactly recoverable by
//! inverting the canonical 180-degree rotation for side 1; the DSU rebuilds
//! through `setup_wall`. EVERY reconstructed state is validated by
//! re-encoding: `encode(&state)` must equal the stored tensor BIT-FOR-BIT,
//! or the sample is dropped and counted (zero tolerance for silent drift).
//!
//! Output shard: `selfplay_states.bin` holds 1620 f32/sample (20 planes),
//! all other blobs byte-copied, manifest rewritten with the new tensor_len.
//!
//! Usage: reencode20 --in <corpus_dir> --out <out_dir> [--limit N]

use std::path::Path;

use quoridor::{encode, encode20, reconstruct_state, TENSOR_LEN, TENSOR_LEN20};

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let get = |flag: &str| -> Option<String> {
        args.iter().position(|a| a == flag).and_then(|i| args.get(i + 1).cloned())
    };
    let input = get("--in").expect("--in <corpus dir>");
    let out_root = get("--out").expect("--out <output dir>");
    let limit: usize = get("--limit").and_then(|v| v.parse().ok()).unwrap_or(usize::MAX);

    let mut shards: Vec<_> = std::fs::read_dir(&input)
        .expect("read corpus dir")
        .filter_map(|e| e.ok())
        .filter(|e| e.path().join("selfplay_states.bin").exists())
        .map(|e| e.path())
        .collect();
    shards.sort();

    let (mut done, mut samples_ok, mut mismatches, mut malformed) = (0usize, 0u64, 0u64, 0u64);
    for shard in shards.iter().take(limit) {
        let states = std::fs::read(shard.join("selfplay_states.bin")).expect("states");
        let players = std::fs::read(shard.join("selfplay_players.bin")).expect("players");
        let n = players.len();
        assert_eq!(states.len(), n * TENSOR_LEN * 4, "shard {shard:?} length mismatch");

        let mut out_states: Vec<u8> = Vec::with_capacity(n * TENSOR_LEN20 * 4);
        let mut keep: Vec<usize> = Vec::with_capacity(n);
        for i in 0..n {
            let row: Vec<f32> = states[i * TENSOR_LEN * 4..(i + 1) * TENSOR_LEN * 4]
                .chunks_exact(4)
                .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                .collect();
            // Shared reconstruction (quoridor::reconstruct_state) — the same
            // inverse the trainer's 16p→20p ingest conversion uses.
            let Some(st) = reconstruct_state(&row, players[i]) else {
                malformed += 1;
                continue;
            };
            // Bit-exact validation against the stored tensor.
            let re16 = encode(&st);
            if re16[..] != row[..] {
                mismatches += 1;
                continue;
            }
            let e20 = encode20(&st);
            for v in e20.iter() {
                out_states.extend_from_slice(&v.to_le_bytes());
            }
            keep.push(i);
            samples_ok += 1;
        }

        // Emit: filtered copies of the aligned blobs + new states + manifest.
        let name = shard.file_name().unwrap().to_string_lossy().to_string();
        let od = Path::new(&out_root).join(&name);
        std::fs::create_dir_all(&od).expect("mk out shard");
        std::fs::write(od.join("selfplay_states.bin"), &out_states).expect("write states");
        let filter_blob = |file: &str, stride: usize| {
            let b = std::fs::read(shard.join(file)).expect(file);
            let mut o = Vec::with_capacity(keep.len() * stride);
            for &i in &keep {
                o.extend_from_slice(&b[i * stride..(i + 1) * stride]);
            }
            std::fs::write(od.join(file), &o).expect(file);
        };
        let pol_stride = {
            let b = std::fs::metadata(shard.join("selfplay_policies.bin")).unwrap().len() as usize;
            b / n
        };
        let aux_stride = {
            let b = std::fs::metadata(shard.join("selfplay_aux.bin")).unwrap().len() as usize;
            b / n
        };
        filter_blob("selfplay_policies.bin", pol_stride);
        filter_blob("selfplay_values.bin", 4);
        filter_blob("selfplay_players.bin", 1);
        filter_blob("selfplay_aux.bin", aux_stride);
        let manifest = format!(
            "{{\n\"format\": \"quoridor-selfplay-v2\",\n\"endian\": \"little\",\n\"dtype\": \"float32\",\n\"order\": \"C\",\n\"n_samples\": {},\n\"n_games\": 0,\n\"tensor_len\": {},\n\"planes\": 20\n}}\n",
            keep.len(),
            TENSOR_LEN20
        );
        std::fs::write(od.join("selfplay_manifest.json"), manifest).expect("manifest");
        done += 1;
        if done % 25 == 0 {
            println!("...{done} shards, {samples_ok} samples, {mismatches} mismatches");
        }
    }
    println!(
        "reencode20: {done} shards, {samples_ok} samples ok, {mismatches} re-encode mismatches, {malformed} malformed"
    );
    assert_eq!(mismatches, 0, "re-encode mismatches indicate a reconstruction bug — investigate before using the output");
}
