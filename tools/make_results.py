"""Build RESULTS.md from the run files in runs/ (standard library only).

    python tools/make_results.py              # writes RESULTS.md
    python tools/make_results.py --stdout     # prints it instead

GitHub Actions runs this on every push that touches runs/. The notebook calls build_markdown() to show the
same tables. Numbers are percentages, mean ± std over seeds.
"""

import argparse
import json
import statistics
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

MODELS = {
    "m1": "PCA + CCA, descriptions",
    "m2": "PCA + CCA, attributes",
    "m3": "LSTM + InfoNCE",
    "m4": "LSTM + MSE (fixed target)",
    "m5": "BoW + InfoNCE",
    "m6": "Attribute MLP + class-level",
    "a1": "LSTM + multi-positive InfoNCE",
}
PROTOCOL = 2   # must match the notebook; older runs (val included test_seen images) are ignored
METRICS = ["top1", "p50", "r1", "r5", "r10", "seen_top1"]
HEAD = ["top-1", "P@50", "R@1", "R@5", "R@10", "seen top-1"]
VAL_METRICS, VAL_HEAD = METRICS[:-1], HEAD[:-1]   # seen accuracy uses test_seen images: test stage only


def load_runs(runs_dir):
    """All run files; if the same run was done twice (two people), keep the latest."""
    latest = {}
    for p in sorted(Path(runs_dir).glob("*.json")):
        r = json.loads(p.read_text())
        if r.get("protocol") != PROTOCOL:
            continue
        if r["name"] not in latest or r["time"] > latest[r["name"]]["time"]:
            latest[r["name"]] = r
    return list(latest.values())


def config_key(r):
    return json.dumps({k: v for k, v in r["config"].items() if k not in ("seed", "epochs")}, sort_keys=True)


def group(runs):
    """(model, config without seed) -> list of runs."""
    g = defaultdict(list)
    for r in runs:
        g[(r["model"], config_key(r))].append(r)
    return g


def stat(rs, metric):
    vals = [r["metrics"][metric] * 100 for r in rs if r["metrics"].get(metric) is not None]
    if not vals:
        return None
    return statistics.mean(vals), (statistics.stdev(vals) if len(vals) > 1 else 0.0)


def fmt(s, digits=1):
    if s is None:
        return "N/A"
    return f"{s[0]:.{digits}f} ± {s[1]:.{digits}f}" if s[1] else f"{s[0]:.{digits}f}"


def short_config(cfg):
    c = {k: v for k, v in json.loads(cfg).items()}
    return ", ".join(f"{k}={v:g}" if isinstance(v, (int, float)) else f"{k}={v}" for k, v in c.items())


def table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(str(x) for x in row) + " |" for row in rows]
    return "\n".join(out)


def full_data(cfg):
    c = json.loads(cfg)
    return c.get("n_desc", 10) == 10 and c.get("img_frac", 1.0) == 1.0


def metric_row(rs, metrics):
    # recall values are around 1%, so they need two decimals to be readable
    return [fmt(stat(rs, m), 2 if m in ("r1", "r5", "r10") else 1) for m in metrics]


def val_choice(val_runs):
    """model -> config chosen on validation (seed-0 val top-1, full data); same rule as the notebook."""
    best = {}
    for (model, cfg), rs in group(val_runs).items():
        s0 = [r["metrics"]["top1"] for r in rs if r.get("seed") in (None, 0)]
        if full_data(cfg) and s0 and (model not in best or (s0[0], cfg) > best[model]):   # ties: larger key
            best[model] = (s0[0], cfg)
    return {m: cfg for m, (_, cfg) in best.items()}


def leaderboard(runs, title, note, metrics, head, chosen=None):
    """Best config per model. With `chosen` (test stage) only the config picked on validation is shown,
    so a test score never selects anything."""
    g = group(runs)
    best = {}
    for (model, cfg), rs in g.items():
        if not full_data(cfg) or model not in MODELS:
            continue
        if chosen is not None and chosen.get(model) != cfg:
            continue
        s = stat(rs, "top1")[0]
        if model not in best or s > best[model][0]:
            best[model] = (s, cfg, rs)
    if not best:
        return []
    rows = []
    for rank, (model, (s, cfg, rs)) in enumerate(sorted(best.items(), key=lambda kv: -kv[1][0]), 1):
        params = rs[0].get("params")
        rows.append([rank, f"**{model}** {MODELS[model]}", short_config(cfg), len(rs)] + metric_row(rs, metrics)
                    + [f"{params:,}" if params else "closed form"])
    return [f"## {title}", note, "",
            table(["#", "model", "best config", "seeds"] + head + ["params"], rows), ""]


def per_model_tables(runs):
    chosen = val_choice(runs)
    out = ["## Every validation config, ranked",
           "Full training data only (10 descriptions, 100% images). Ranked by the mean over the seeds that were run. "
           "The config marked ✔ is the chosen one: it is picked by seed-0 top-1 alone and then run with two more seeds, "
           "so its three-seed mean can rank below a config that has only its seed-0 run.", ""]
    g = group(runs)
    for model in MODELS:
        items = [(cfg, rs) for (m, cfg), rs in g.items() if m == model and full_data(cfg)]
        if not items:
            continue
        items.sort(key=lambda it: -stat(it[1], "top1")[0])
        rows = [[i, short_config(cfg) + (" ✔" if chosen.get(model) == cfg else ""), len(rs)] + metric_row(rs, VAL_METRICS)
                + [round(statistics.mean(r["best_epoch"] for r in rs)) if rs[0].get("best_epoch") else "-"]
                for i, (cfg, rs) in enumerate(items, 1)]
        out += [f"<details><summary><b>{model}</b> {MODELS[model]} · {len(items)} configs · "
                f"best top-1 {fmt(stat(items[0][1], 'top1'))}</summary>", "",
                table(["#", "config", "seeds"] + VAL_HEAD + ["best epoch"], rows), "", "</details>", ""]
    return out


def cca_by_pca(runs):
    cca = [r for r in runs if r["model"] in ("m1", "m2")]
    if not cca:
        return []
    dims = sorted({r["config"]["pca"] for r in cca})
    rows = []
    for d in dims:
        row = [d]
        for m in ("m1", "m2"):
            rs = [r for r in cca if r["model"] == m and r["config"]["pca"] == d]
            if rs:
                b = max(rs, key=lambda r: r["metrics"]["top1"])
                row.append(f"{b['metrics']['top1'] * 100:.1f} (k={b['extra']['k_eff']}, reg={b['config']['reg']:g})")
            else:
                row.append("-")
        rows.append(row)
    return ["## CCA: accuracy vs image PCA dimension (val)", "Best val top-1 over directions k and regularization.", "",
            table(["image PCA", "m1 descriptions", "m2 attributes"], rows), ""]


def ablation_a(runs, stage, chosen=None):
    """Val: unseen (val-class) top-1 only. Test: unseen top-1 and seen top-1 on the held-out seen images."""
    g = group(runs)
    rows = []
    for model in ("m3", "a1"):
        items = [(cfg, rs) for (m, cfg), rs in g.items() if m == model and full_data(cfg)
                 and (chosen is None or chosen.get(model) == cfg)]
        if items:
            cfg, rs = max(items, key=lambda it: stat(it[1], "top1")[0])
            rows.append([f"{model} {MODELS[model]}", short_config(cfg), len(rs), fmt(stat(rs, "top1"))]
                        + ([fmt(stat(rs, "seen_top1"))] if stage == "test" else []))
    if len(rows) < 2:
        return []
    head = ["model", "config", "seeds", "unseen top-1"] + (["seen top-1"] if stage == "test" else [])
    return [f"## Ablation (a): standard vs multi-positive InfoNCE ({stage})", "", table(head, rows), ""]


def ablation_c(runs):
    rs_all = [r for r in runs if r["model"] in ("m3", "m5")]
    pts = defaultdict(list)
    for r in rs_all:
        c = r["config"]
        pts[(r["model"], c["lr"], c["wd"], c["n_desc"], c["img_frac"])].append(r)
    combos = {(k[0], k[1], k[2]) for k in pts if (k[3], k[4]) != (10, 1.0)}
    if not combos:
        return []
    out = ["## Ablation (c): accuracy vs amount of training text (val top-1)", ""]
    for model, lr, wd in sorted(combos):
        rows = []
        for n in (1, 2, 5, 10):
            rows.append([n] + [fmt(stat(pts.get((model, lr, wd, n, f), []), "top1")) if pts.get((model, lr, wd, n, f))
                               else "-" for f in (0.25, 0.5, 1.0)])
        out += [f"**{model}** {MODELS[model]} (lr={lr:g}, wd={wd:g})", "",
                table(["descriptions / image", "25% images", "50% images", "100% images"], rows), ""]
    return out


def build_markdown(runs_dir=ROOT / "runs"):
    runs = load_runs(runs_dir)
    val = [r for r in runs if r["stage"] == "val"]
    test = [r for r in runs if r["stage"] == "test"]
    who = defaultdict(int)
    for r in runs:
        who[r["who"]] += 1
    latest = max((r["time"] for r in runs), default="-")
    out = ["# Results", "",
           "_Auto-generated by `tools/make_results.py` from `runs/`. Do not edit by hand._", "",
           f"{len(runs)} runs ({len(val)} val, {len(test)} test) · latest {latest} · "
           + ", ".join(f"{w}: {n}" for w, n in sorted(who.items())), ""]
    if test:
        out += leaderboard(test, "Test: 50 unseen classes (final)",
                           "Refit on 150 seen classes, evaluated once. Chance top-1 = 2%. "
                           "Seen top-1: held-out images of the 150 seen classes. "
                           "Only the config chosen on validation is shown.", METRICS, HEAD, val_choice(val))
        out += ablation_a(test, "test", val_choice(val))
    else:
        out += ["## Test: 50 unseen classes (final)", "Locked until the FINAL cell runs.", ""]
    out += leaderboard(val, "Validation leaderboard: 50 val classes",
                       "Config chosen per model: best seed-0 val top-1 (the rule the notebook uses). "
                       "Val images are trainval images of the 50 val classes.", VAL_METRICS, VAL_HEAD, val_choice(val))
    out += cca_by_pca(val) + ablation_a(val, "val", val_choice(val)) + ablation_c(val) + per_model_tables(val)
    return "\n".join(out).rstrip() + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=Path, default=ROOT / "runs")
    ap.add_argument("--out", type=Path, default=ROOT / "RESULTS.md")
    ap.add_argument("--stdout", action="store_true")
    args = ap.parse_args()
    md = build_markdown(args.runs)
    if args.stdout:
        print(md)
    else:
        args.out.write_text(md)
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
