"""One-shot sidecar: tail a pretrain ddp log and mirror step lines to wandb.
Usage: python3 pretrain_logtail.py <logfile> <run-name>
Exits when the log says "pretrain complete"."""
import os, re, sys, time
import wandb

log, name = sys.argv[1], sys.argv[2]
pat = re.compile(
    r"step (\d+)/(\d+)\s+loss ([\d.]+) \(kl ([\d.]+) mse ([\d.]+)\)\s+"
    r"lr ([\d.eE+-]+)\s+([\d.]+) min elapsed"
)
run = wandb.init(project=os.environ.get("WANDB_PROJECT", "quoridor-az"), name=name)
seen = 0
while True:
    with open(log, errors="replace") as f:
        text = f.read()
    for m in pat.finditer(text):
        step = int(m.group(1))
        if step <= seen:
            continue
        seen = step
        run.log({"loss": float(m.group(3)), "policy_kl": float(m.group(4)),
                 "value_mse": float(m.group(5)), "lr": float(m.group(6)),
                 "minutes": float(m.group(7))}, step=step)
    if "pretrain complete" in text:
        break
    time.sleep(60)
run.finish()
