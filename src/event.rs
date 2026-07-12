//! Structured NDJSON event stream — the Rust side of wandb logging.
//!
//! The training/self-play/eval pipeline is native Rust+tch; wandb is a Python
//! library. Rather than link a Python runtime into the engine, this module writes
//! a **structured NDJSON event stream** (one JSON object per line) to a file, and a
//! standalone Python sidecar (`python/quoridor_az/wandb_bridge.py`) tails that file
//! and forwards every event to Weights & Biases. Rust never links wandb.
//!
//! ## Zero-dependency, always compiled
//! This module is `std`-only (no serde, no tch, no crossbeam) and lives OUTSIDE the
//! `nn` feature gate so the std-only self-play/eval paths can emit too. The default
//! `cargo build` therefore keeps its zero-dep property — the emitter is just
//! `std::fs` file writes.
//!
//! ## Off by default, env-driven
//! Emission is controlled purely by environment variables (NOT by
//! [`crate::OrchestratorConfig`], so the config KV round-trip surface is untouched):
//!   * `QUORIDOR_EVENTS=<path>` — write the NDJSON stream to `<path>`.
//!   * `QUORIDOR_WANDB=1`       — shorthand: emit to `metrics/events.ndjson` (if
//!                                `QUORIDOR_EVENTS` is unset) AND auto-spawn the
//!                                Python bridge as a child process.
//!   * `QUORIDOR_PYTHON=<exe>`  — python used to spawn the bridge (default `python`).
//! With neither set, [`make_sink`] returns a [`NullSink`]: zero file writes, zero
//! overhead, byte-identical behavior to a build without this module.
//!
//! ## Determinism (hard constraint)
//! The emitter NEVER draws from any RNG and NEVER reorders games/batches — it only
//! reads already-finalized data. Self-play per-game events are emitted from the
//! post-sort (game-index order) outcome list, so the stream is identical for
//! `workers=1` vs `workers=K` on CPU/fp32 (the Phase 5.3 byte-identity contract).
//! Writes are best-effort: `emit` swallows I/O errors so it can never introduce a
//! panic path (release builds are `panic=abort`).

use std::fs::{File, OpenOptions};
use std::io::{self, BufWriter, Write};
use std::path::Path;
use std::process::{Child, Command};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;
use std::time::Instant;

/// Format a finite `f64` at 6 dp, or `"null"` for non-finite (JSON has no NaN/inf).
/// Mirrors `orchestrate::jf` so the two sinks share number semantics.
fn jf(x: f64) -> String {
    if x.is_finite() {
        format!("{x:.6}")
    } else {
        "null".to_string()
    }
}

/// Append `v` to `out` as a JSON string literal (with surrounding quotes),
/// escaping the characters JSON requires. Keeps `config_kv` (which contains
/// newlines and `=`) and free-text `reason`/`message` fields valid.
fn push_json_str(out: &mut String, v: &str) {
    out.push('"');
    for c in v.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
}

/// A single NDJSON event under construction. Callers chain typed setters; the sink
/// prepends the `{"event":..,"t":..,"seq":..` envelope and closing brace. Field
/// bodies are accumulated with a leading `,` so they splice after the envelope.
pub struct EventBuilder {
    event: String,
    body: String,
}

impl EventBuilder {
    /// Start an event of the given discriminator type (e.g. `"iter"`).
    pub fn new(event: &str) -> Self {
        EventBuilder { event: event.to_string(), body: String::new() }
    }

    fn key(&mut self, k: &str) {
        self.body.push_str(",\"");
        self.body.push_str(k);
        self.body.push_str("\":");
    }

    /// Signed integer field.
    pub fn int(mut self, k: &str, v: i64) -> Self {
        self.key(k);
        self.body.push_str(&v.to_string());
        self
    }
    /// Unsigned integer field.
    pub fn uint(mut self, k: &str, v: u64) -> Self {
        self.key(k);
        self.body.push_str(&v.to_string());
        self
    }
    /// `usize` field (rendered as an integer).
    pub fn usize_(self, k: &str, v: usize) -> Self {
        self.uint(k, v as u64)
    }
    /// Float field (finite → 6 dp number, non-finite → `null`).
    pub fn f(mut self, k: &str, v: f64) -> Self {
        self.key(k);
        self.body.push_str(&jf(v));
        self
    }
    /// Optional float field (`None` → `null`).
    pub fn opt_f(mut self, k: &str, v: Option<f64>) -> Self {
        self.key(k);
        match v {
            Some(x) => self.body.push_str(&jf(x)),
            None => self.body.push_str("null"),
        }
        self
    }
    /// Boolean field.
    pub fn boolean(mut self, k: &str, v: bool) -> Self {
        self.key(k);
        self.body.push_str(if v { "true" } else { "false" });
        self
    }
    /// Optional boolean field (`None` → `null`).
    pub fn opt_b(mut self, k: &str, v: Option<bool>) -> Self {
        self.key(k);
        self.body.push_str(match v {
            Some(true) => "true",
            Some(false) => "false",
            None => "null",
        });
        self
    }
    /// String field (JSON-escaped).
    pub fn s(mut self, k: &str, v: &str) -> Self {
        self.key(k);
        push_json_str(&mut self.body, v);
        self
    }
}

/// A destination for NDJSON events. Implementors must be cheap when disabled — hot
/// callers guard with [`EventSink::enabled`] to skip building an [`EventBuilder`].
pub trait EventSink: Send + Sync {
    /// Serialize and write one event (best-effort; must not panic).
    fn emit(&self, ev: EventBuilder);
    /// Flush buffered bytes to disk (called at iteration boundaries).
    fn flush(&self) {}
    /// `false` for the no-op sink, so hot paths can skip event construction.
    fn enabled(&self) -> bool {
        true
    }
}

/// The no-op sink used when logging is disabled: drops every event, reports
/// `enabled() == false`. This is the default from [`make_sink`].
pub struct NullSink;

impl EventSink for NullSink {
    fn emit(&self, _ev: EventBuilder) {}
    fn enabled(&self) -> bool {
        false
    }
}

/// Append-only buffered NDJSON file sink. Stamps every event with a monotonic
/// wall-clock `t` (seconds since sink creation) and a `seq` counter (total order
/// even when several events share a `t`).
pub struct NdjsonSink {
    inner: Mutex<BufWriter<File>>,
    start: Instant,
    seq: AtomicU64,
}

impl NdjsonSink {
    /// Create (or append to) the NDJSON file at `path`, creating parent dirs.
    pub fn create(path: &str) -> io::Result<Self> {
        if let Some(parent) = Path::new(path).parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)?;
            }
        }
        let f = OpenOptions::new().create(true).append(true).open(path)?;
        Ok(NdjsonSink {
            inner: Mutex::new(BufWriter::new(f)),
            start: Instant::now(),
            seq: AtomicU64::new(0),
        })
    }
}

impl EventSink for NdjsonSink {
    fn emit(&self, ev: EventBuilder) {
        let t = self.start.elapsed().as_secs_f64();
        let seq = self.seq.fetch_add(1, Ordering::Relaxed);
        let mut line = String::with_capacity(ev.body.len() + 48);
        line.push_str("{\"event\":");
        push_json_str(&mut line, &ev.event);
        line.push_str(",\"t\":");
        line.push_str(&jf(t));
        line.push_str(",\"seq\":");
        line.push_str(&seq.to_string());
        line.push_str(&ev.body); // each field starts with ','
        line.push_str("}\n");
        if let Ok(mut w) = self.inner.lock() {
            let _ = w.write_all(line.as_bytes()); // best-effort; never panics
        }
    }
    fn flush(&self) {
        if let Ok(mut w) = self.inner.lock() {
            let _ = w.flush();
        }
    }
}

/// Resolve the NDJSON output path from the environment, or `None` when logging is
/// disabled. `QUORIDOR_EVENTS` wins; else `QUORIDOR_WANDB=1` implies the default
/// `metrics/events.ndjson`.
pub fn resolve_events_path() -> Option<String> {
    if let Ok(p) = std::env::var("QUORIDOR_EVENTS") {
        if !p.is_empty() {
            return Some(p);
        }
    }
    if std::env::var("QUORIDOR_WANDB").ok().as_deref() == Some("1") {
        return Some("metrics/events.ndjson".to_string());
    }
    None
}

/// Build the event sink for this run: an [`NdjsonSink`] when
/// [`resolve_events_path`] yields a path (returned alongside for bridge spawning),
/// else a [`NullSink`]. A file-open failure degrades to `NullSink` with a warning
/// rather than aborting the run.
pub fn make_sink() -> (Box<dyn EventSink>, Option<String>) {
    match resolve_events_path() {
        Some(p) => match NdjsonSink::create(&p) {
            Ok(s) => (Box::new(s), Some(p)),
            Err(e) => {
                eprintln!("wandb: failed to create event sink at {p}: {e} — logging disabled");
                (Box::new(NullSink), None)
            }
        },
        None => (Box::new(NullSink), None),
    }
}

/// When `QUORIDOR_WANDB=1`, spawn `python -m quoridor_az.wandb_bridge <events_path>
/// --from-start` as a child process (inheriting env, incl. `WANDB_*`) so metrics
/// stream to wandb live. Returns the [`Child`] so the caller can `wait()` at the
/// end (the bridge exits cleanly on the `run_summary` event). Any spawn failure is
/// logged and returns `None` — the run proceeds and the NDJSON file is still
/// written for later `--from-start` replay.
pub fn spawn_bridge_if_enabled(events_path: &str) -> Option<Child> {
    if std::env::var("QUORIDOR_WANDB").ok().as_deref() != Some("1") {
        return None;
    }
    let python = std::env::var("QUORIDOR_PYTHON").unwrap_or_else(|_| "python".to_string());
    // The `quoridor_az` package lives under `python/` and is NOT pip-installed, so
    // `python -m quoridor_az.wandb_bridge` from the repo root can't import it by
    // default. Prepend `python` (relative to the driver's cwd == repo root) to
    // PYTHONPATH so the module resolves while the events path stays repo-root-relative.
    let sep = if cfg!(windows) { ';' } else { ':' };
    let pythonpath = match std::env::var("PYTHONPATH") {
        Ok(p) if !p.is_empty() => format!("python{sep}{p}"),
        _ => "python".to_string(),
    };
    match Command::new(&python)
        .env("PYTHONPATH", pythonpath)
        .args(["-m", "quoridor_az.wandb_bridge", events_path, "--from-start"])
        .spawn()
    {
        Ok(child) => {
            eprintln!(
                "wandb: spawned bridge `{python} -m quoridor_az.wandb_bridge {events_path} \
                 --from-start` (pid {})",
                child.id()
            );
            Some(child)
        }
        Err(e) => {
            eprintln!(
                "wandb: failed to spawn bridge ({python} -m quoridor_az.wandb_bridge): {e}\n\
                 wandb: NDJSON is still written to {events_path}; run the bridge manually to sync."
            );
            None
        }
    }
}

/// Best-effort wait for a spawned bridge child to finish flushing to wandb. Called
/// after the final `run_summary` event; the bridge exits promptly on that sentinel.
pub fn join_bridge(bridge: Option<Child>) {
    if let Some(mut child) = bridge {
        let _ = child.wait();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn builder_renders_envelope_free_body_with_leading_commas() {
        let ev = EventBuilder::new("iter")
            .usize_("iter", 3)
            .f("loss", 0.5)
            .opt_f("win_rate", None)
            .boolean("did_eval", true)
            .s("reason", "a \"quoted\"\nline");
        // Body is the field tail (no envelope); each field starts with ','.
        assert!(ev.body.starts_with(",\"iter\":3"));
        assert!(ev.body.contains(",\"loss\":0.500000"));
        assert!(ev.body.contains(",\"win_rate\":null"));
        assert!(ev.body.contains(",\"did_eval\":true"));
        // String escaping: embedded quote -> \" and newline -> \n (literal
        // backslash sequences in the output bytes).
        assert!(ev.body.contains("\\\"quoted\\\""));
        assert!(ev.body.contains("\\nline"));
    }

    #[test]
    fn ndjson_sink_writes_valid_lines() {
        let dir = std::env::temp_dir().join(format!("quoridor_event_test_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("events.ndjson");
        let p = path.to_str().unwrap();
        {
            let sink = NdjsonSink::create(p).unwrap();
            assert!(sink.enabled());
            sink.emit(EventBuilder::new("run_start").usize_("iterations", 2));
            sink.emit(EventBuilder::new("iter").usize_("iter", 0).f("loss", 1.25));
            sink.flush();
        }
        let text = std::fs::read_to_string(p).unwrap();
        let lines: Vec<&str> = text.lines().collect();
        assert_eq!(lines.len(), 2);
        for l in &lines {
            assert!(l.starts_with("{\"event\":"));
            assert!(l.contains("\"t\":"));
            assert!(l.contains("\"seq\":"));
            assert!(l.ends_with('}'));
        }
        assert!(lines[0].contains("\"event\":\"run_start\""));
        assert!(lines[1].contains("\"loss\":1.250000"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn null_sink_is_disabled_and_drops() {
        let sink = NullSink;
        assert!(!sink.enabled());
        sink.emit(EventBuilder::new("iter").usize_("iter", 0)); // no panic, no output
        sink.flush();
    }
}
