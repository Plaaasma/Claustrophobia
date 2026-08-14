//! `pns` — proof-number search over Quoridor positions (soft-solve program,
//! part 2): attempt to PROVE a forced win for one side from a given position.
//!
//! Classic best-first PN search on an explicit tree (not a DAG — transposition
//! sharing is what causes GHI unsoundness, so v1 forgoes it):
//!   * OR nodes (prover to move): proven if ANY child proven; pn = min child
//!     pn, dn = sum child dn.
//!   * AND nodes (opponent to move): proven if ALL children proven; pn = sum,
//!     dn = min.
//!   * Repetition along the path counts as a DRAW = disproof of the win goal
//!     (sound: a draw is not a win; it can only under-claim).
//!   * Hands-empty subtrees resolve EXACTLY via the memoized retrograde
//!     oracle (solve::Oracle) — no expansion needed.
//!
//! Verdicts: PROVEN_WIN is a mathematical proof. DISPROVEN means the full
//! tree was resolved with no forced win (true "no win" — draws/losses only).
//! INCONCLUSIVE means the node budget ran out.
//!
//! Usage:
//!   pns [--moves "e2 e8 e3"] [--prover 0|1] [--max-nodes N] [--report M]
//! Env: QUORIDOR_PNS_MOVES / _PROVER / _MAX_NODES override missing args.

use std::collections::HashMap;

use quoridor::solve::Oracle;
use quoridor::{apply_opening_line, generate_all_moves, GameState, Move, MoveBuf};

const INF: u64 = u64::MAX / 4;

struct Node {
    state: GameState,
    pn: u64,
    dn: u64,
    children: Vec<u32>, // node ids; empty until expanded
    moves: Vec<Move>,
    expanded: bool,
}

struct Tree {
    nodes: Vec<Node>,
    prover: u8,
    oracle: Oracle,
    oracle_resolved: u64,
}

#[inline]
fn pos_key(s: &GameState) -> (u64, u64, u8, u8, u8, u8, u8) {
    (s.wall_h, s.wall_v, s.pawn[0], s.pawn[1], s.walls_left[0], s.walls_left[1], s.side)
}

impl Tree {
    /// Leaf initialization: terminal / oracle-exact / fresh (1,1).
    fn init_leaf(&mut self, id: u32, path_seen: &HashMap<(u64, u64, u8, u8, u8, u8, u8), u32>) {
        let s = self.nodes[id as usize].state;
        if s.is_terminal() {
            // make_move flipped side: the side to move LOST (mover reached goal).
            let mover = 1 - s.side;
            if mover == self.prover {
                self.nodes[id as usize].pn = 0;
                self.nodes[id as usize].dn = INF;
            } else {
                self.nodes[id as usize].pn = INF;
                self.nodes[id as usize].dn = 0;
            }
            return;
        }
        if path_seen.contains_key(&pos_key(&s)) {
            // Repetition on the path: draw class => not a win for the prover.
            self.nodes[id as usize].pn = INF;
            self.nodes[id as usize].dn = 0;
            return;
        }
        if s.walls_left == [0, 0] {
            if let Some((v, _)) = self.oracle.value(&s) {
                self.oracle_resolved += 1;
                let stm_win = v == 1;
                let prover_wins = if s.side == self.prover { stm_win } else { v == -1 };
                if prover_wins {
                    self.nodes[id as usize].pn = 0;
                    self.nodes[id as usize].dn = INF;
                } else {
                    // Draw or prover loss: either way, not a prover win.
                    self.nodes[id as usize].pn = INF;
                    self.nodes[id as usize].dn = 0;
                }
                return;
            }
        }
        self.nodes[id as usize].pn = 1;
        self.nodes[id as usize].dn = 1;
    }

    fn expand(&mut self, id: u32, path_seen: &HashMap<(u64, u64, u8, u8, u8, u8, u8), u32>) {
        let s = self.nodes[id as usize].state;
        let mut buf = MoveBuf::new();
        generate_all_moves(&s, &mut buf);
        let mut ids = Vec::with_capacity(buf.as_slice().len());
        let mut moves = Vec::with_capacity(buf.as_slice().len());
        for &mv in buf.as_slice() {
            let mut c = s;
            c.make_move(mv);
            let cid = self.nodes.len() as u32;
            self.nodes.push(Node {
                state: c,
                pn: 1,
                dn: 1,
                children: Vec::new(),
                moves: Vec::new(),
                expanded: false,
            });
            self.init_leaf(cid, path_seen);
            ids.push(cid);
            moves.push(mv);
        }
        let n = &mut self.nodes[id as usize];
        n.children = ids;
        n.moves = moves;
        n.expanded = true;
    }

    fn backup(&mut self, id: u32) {
        let is_or = self.nodes[id as usize].state.side == self.prover;
        let (mut pn, mut dn) = if is_or { (INF, 0u64) } else { (0u64, INF) };
        let children = self.nodes[id as usize].children.clone();
        for cid in children {
            let c = &self.nodes[cid as usize];
            if is_or {
                pn = pn.min(c.pn);
                dn = dn.saturating_add(c.dn).min(INF);
            } else {
                pn = pn.saturating_add(c.pn).min(INF);
                dn = dn.min(c.dn);
            }
        }
        self.nodes[id as usize].pn = pn;
        self.nodes[id as usize].dn = dn;
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let get = |flag: &str, env: &str| -> Option<String> {
        args.iter()
            .position(|a| a == flag)
            .and_then(|i| args.get(i + 1).cloned())
            .or_else(|| std::env::var(env).ok())
    };
    let moves_str = get("--moves", "QUORIDOR_PNS_MOVES").unwrap_or_default();
    let max_nodes: usize =
        get("--max-nodes", "QUORIDOR_PNS_MAX_NODES").and_then(|v| v.parse().ok()).unwrap_or(2_000_000);
    let report: usize = get("--report", "QUORIDOR_PNS_REPORT").and_then(|v| v.parse().ok()).unwrap_or(200_000);

    let mut root_state = GameState::start();
    let line: Vec<String> = moves_str.split_whitespace().map(|s| s.to_string()).collect();
    let applied = apply_opening_line(&mut root_state, &line);
    if applied as usize != line.len() {
        eprintln!("WARNING: only {applied}/{} opening moves applied", line.len());
    }
    let prover: u8 = get("--prover", "QUORIDOR_PNS_PROVER")
        .and_then(|v| v.parse().ok())
        .unwrap_or(root_state.side);

    println!(
        "pns: prover=p{prover} after {} plies (side to move: p{}), max_nodes={max_nodes}",
        applied, root_state.side
    );

    let mut tree = Tree {
        nodes: vec![Node {
            state: root_state,
            pn: 1,
            dn: 1,
            children: Vec::new(),
            moves: Vec::new(),
            expanded: false,
        }],
        prover,
        oracle: Oracle::new(256),
        oracle_resolved: 0,
    };
    let empty = HashMap::new();
    tree.init_leaf(0, &empty);

    let t0 = std::time::Instant::now();
    let mut expansions = 0usize;
    while tree.nodes[0].pn != 0 && tree.nodes[0].dn != 0 && tree.nodes.len() < max_nodes {
        // Descend to the most-proving node, tracking the path + repetition set.
        let mut path: Vec<u32> = vec![0];
        let mut path_seen: HashMap<(u64, u64, u8, u8, u8, u8, u8), u32> = HashMap::new();
        let mut id = 0u32;
        loop {
            path_seen.insert(pos_key(&tree.nodes[id as usize].state), id);
            if !tree.nodes[id as usize].expanded {
                break;
            }
            let is_or = tree.nodes[id as usize].state.side == tree.prover;
            let children = &tree.nodes[id as usize].children;
            // OR: follow min-pn child; AND: follow min-dn child.
            let mut best: Option<(u32, u64)> = None;
            for &cid in children {
                let c = &tree.nodes[cid as usize];
                if c.pn == 0 && is_or || c.dn == 0 && !is_or {
                    continue; // already decided in this node's favor elsewhere
                }
                let score = if is_or { c.pn } else { c.dn };
                if score >= INF {
                    continue; // decided against; not most-proving
                }
                if best.map_or(true, |(_, b)| score < b) {
                    best = Some((cid, score));
                }
            }
            let Some((next, _)) = best else { break };
            id = next;
            path.push(id);
        }
        // Expand the frontier node and back up along the path.
        tree.expand(id, &path_seen);
        expansions += 1;
        for &nid in path.iter().rev() {
            tree.backup(nid);
        }
        if expansions % report == 0 {
            println!(
                "  {expansions} expansions, {} nodes, root pn={} dn={}, oracle_resolved={}, {:.1}s",
                tree.nodes.len(),
                tree.nodes[0].pn.min(9_999_999),
                tree.nodes[0].dn.min(9_999_999),
                tree.oracle_resolved,
                t0.elapsed().as_secs_f32()
            );
        }
    }

    let verdict = if tree.nodes[0].pn == 0 {
        "PROVEN_WIN"
    } else if tree.nodes[0].dn == 0 {
        "DISPROVEN (no forced win; draw/loss only)"
    } else {
        "INCONCLUSIVE (budget exhausted)"
    };
    println!(
        "verdict: {verdict} | {} nodes, {} expansions, oracle_resolved={}, {:.1}s",
        tree.nodes.len(),
        expansions,
        tree.oracle_resolved,
        t0.elapsed().as_secs_f32()
    );
    if tree.nodes[0].pn == 0 {
        // Print one proven line: at OR nodes pick a proven child, at AND any.
        let mut id = 0u32;
        let mut line = Vec::new();
        while tree.nodes[id as usize].expanded && line.len() < 40 {
            let n = &tree.nodes[id as usize];
            let is_or = n.state.side == tree.prover;
            let mut next = None;
            for (i, &cid) in n.children.iter().enumerate() {
                let ok = if is_or { tree.nodes[cid as usize].pn == 0 } else { true };
                if ok {
                    next = Some((cid, n.moves[i]));
                    if is_or {
                        break;
                    }
                }
            }
            let Some((cid, mv)) = next else { break };
            line.push(format!("{mv:?}"));
            id = cid;
        }
        println!("proven line (prover POV sample): {}", line.join(" "));
    }
}
