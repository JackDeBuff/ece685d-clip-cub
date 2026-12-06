"""Ablation (d): linear encoders trained with the learned objectives, to separate nonlinearity from objective.

    python tools/ablation_d.py            # print the tables from optional/ablation_d.json
    python tools/ablation_d.py --rerun    # train and evaluate again (about a minute), then rewrite the files

Two models use the same inputs as the CCA baseline on descriptions (256 image PCA components, 256 SVD components of
the TF-IDF sentence vectors, both standardized on the training set) and only linear maps:

    lin_nce   linear image map + linear text map, symmetric InfoNCE with a learned temperature
    lin_mse   linear text map regressed onto the fixed whitened image PCA target, MSE

Against CCA they change only the objective. Against LSTM + InfoNCE and LSTM + MSE they change only the encoders.

The protocol is the notebook's: learning rate x weight decay on the validation classes with seed 0, the best setting
with seeds 1 and 2, then a refit on the 150 seen classes for the mean best epoch and one evaluation on the test
classes with seeds 0, 1 and 2. The notebook's own definition cells are executed for the data, the splits, the
metrics and the loss, never the cells that run grids or push. Writes optional/ablation_d.json and
RESULTS_ABLATION_D.md.
"""

import argparse
import contextlib
import copy
import io
import json
import os
import statistics as st
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.decomposition import PCA

ROOT = Path(__file__).resolve().parent.parent
OUT_JSON, OUT_MD = ROOT / "optional" / "ablation_d.json", ROOT / "RESULTS_ABLATION_D.md"
NAMES = {"lin_nce": "Linear + InfoNCE", "lin_mse": "Linear + MSE"}
LRS, WDS, SEEDS, DIM = [1e-3, 3e-4], [0.0, 1e-4, 1e-2], (0, 1, 2), 256


def load_notebook():
    """Execute the notebook's definition cells (everything before section 9, the grids)."""
    os.chdir(ROOT)
    nb = json.loads((ROOT / "project4.ipynb").read_text())
    ns, codes = {}, []
    for cell in nb["cells"]:
        text = "".join(cell["source"])
        if cell["cell_type"] == "markdown" and text.startswith("## 9."):
            break
        if cell["cell_type"] == "code":
            codes.append(text)
    exec(codes[0], ns)                                       # CONFIG
    ns.update(RUN_TEST=True, PUSH=False)                     # the test split is read only in the final stage below
    for text in codes[1:]:
        with contextlib.redirect_stdout(io.StringIO()):
            exec(text, ns)
    return ns


_feat = {}


def features(ns, split):
    """Fixed inputs of one stage: whitened image PCA and standardized TF-IDF/SVD sentence features."""
    if split["stage"] in _feat:
        return _feat[split["stage"]]
    X, Y, dev = ns["X_ALL"], ns["Y_ALL"], ns["DEVICE"]
    fit, E, S = split["fit_idx"], split["eval_idx"], split["seen_idx"]
    white = PCA(DIM, whiten=True, random_state=0).fit(X[fit])            # the target u(v) of LSTM + MSE
    img = lambda idx: torch.tensor(white.transform(X[idx]), dtype=torch.float32)
    tfidf, svd, T_fit = ns["text_features"](split)
    sents, owner = ns["all_sentences"](fit)
    assert np.array_equal(owner, np.repeat(np.arange(len(fit)), 10))
    mu, sd = T_fit.mean(0), T_fit.std(0)
    txt = lambda sentences: torch.tensor((svd.transform(tfidf.transform(sentences)) - mu) / sd, dtype=torch.float32)
    es, eo = ns["all_sentences"](E)
    Z_fit = torch.tensor((T_fit - mu) / sd, dtype=torch.float32)
    f = dict(U_fit=img(fit).to(dev), Z_fit=Z_fit.view(len(fit), 10, -1).to(dev), Z_fit_flat=Z_fit.to(dev),
             y_fit_sent=Y[fit][owner], U_eval=img(E).to(dev), Z_eval=txt(es).to(dev), eval_owner=eo,
             y_eval_sent=Y[E][eo], U_seen=img(S).to(dev) if S is not None else None)
    _feat[split["stage"]] = f
    return f


def run(ns, model, cfg, split):
    t0 = time.time()
    ns["seed_everything"](cfg["seed"])
    dev, Y, f = ns["DEVICE"], ns["Y_ALL"], features(ns, split)
    img_lin = nn.Linear(DIM, DIM).to(dev) if model == "lin_nce" else None
    txt_lin = nn.Linear(DIM, DIM).to(dev)
    scale = ns["LogitScale"]().to(dev) if model == "lin_nce" else None
    modules = [m for m in (img_lin, txt_lin, scale) if m is not None]
    opt = torch.optim.AdamW([p for m in modules for p in m.parameters()], lr=cfg["lr"], weight_decay=cfg["wd"])

    @torch.no_grad()
    def embed_images(U):
        return (img_lin(U) if img_lin is not None else U).cpu()

    @torch.no_grad()
    def embed_sents(Z):
        return txt_lin(Z).cpu()

    E, eval_c, fit_c = split["eval_idx"], split["eval_c"], split["fit_c"]

    def val_top1():
        protos = ns["prototypes"](embed_sents(f["Z_eval"]), f["y_eval_sent"], eval_c)
        return ns["per_class_top1"](embed_images(f["U_eval"]), Y[E], protos, eval_c)[0]

    fixed = cfg.get("epochs")
    history, best, best_epoch, best_state = dict(loss=[], val_top1=[]), -1.0, 0, None
    n = len(split["fit_idx"])
    for epoch in range(1, (fixed or ns["MAX_EPOCHS"]) + 1):
        order, total = torch.randperm(n, device=dev), 0.0
        for s in range(0, n, ns["BATCH"]):
            b = order[s:s + ns["BATCH"]]
            if len(b) < 2:
                continue
            t = txt_lin(f["Z_fit"][b, torch.randint(10, (len(b),), device=dev)])
            loss = ns["infonce"](img_lin(f["U_fit"][b]), t, scale()) if model == "lin_nce" else F.mse_loss(t, f["U_fit"][b])
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(b)
        history["loss"].append(round(total / n, 4))
        if fixed:
            continue
        acc = val_top1()
        history["val_top1"].append(round(acc, 4))
        if acc > best:
            best, best_epoch, best_state = acc, epoch, [copy.deepcopy(m.state_dict()) for m in modules]
        elif epoch - best_epoch >= ns["PATIENCE"]:
            break
    if best_state is not None:
        for m, state in zip(modules, best_state):
            m.load_state_dict(state)

    d_emb = embed_sents(f["Z_eval"])
    protos = ns["prototypes"](d_emb, f["y_eval_sent"], eval_c)
    metrics, _, _, _ = ns["evaluate"](embed_images(f["U_eval"]), Y[E], protos, eval_c, d_emb, f["eval_owner"])
    if f["U_seen"] is not None:                                          # final stage only
        seen_protos = ns["prototypes"](embed_sents(f["Z_fit_flat"]), f["y_fit_sent"], fit_c)
        metrics["seen_top1"] = ns["per_class_top1"](embed_images(f["U_seen"]), Y[split["seen_idx"]], seen_protos, fit_c)[0]
    return dict(model=model, stage=split["stage"], config=cfg, seed=cfg["seed"], best_epoch=fixed or best_epoch,
                metrics={k: round(v, 4) if isinstance(v, float) else v for k, v in metrics.items()},
                params=sum(p.numel() for m in modules for p in m.parameters()), history=history,
                final_tau=round(1 / scale().item(), 4) if scale is not None else None,
                seconds=round(time.time() - t0, 1), device=str(dev), time=time.strftime("%Y-%m-%dT%H:%M:%S"))


def experiment(who, val_only=False):
    ns = load_notebook()
    V = ns["make_split"]("val")
    runs, chosen = [], {}
    for model in NAMES:
        tune = [run(ns, model, dict(lr=lr, wd=wd, seed=0), V) for lr in LRS for wd in WDS]
        key = lambda r: (r["metrics"]["top1"], json.dumps({k: v for k, v in r["config"].items() if k != "seed"}, sort_keys=True))
        best = max(tune, key=key)                                        # same rule as the notebook: ties -> larger key
        lr, wd = best["config"]["lr"], best["config"]["wd"]
        more = [run(ns, model, dict(lr=lr, wd=wd, seed=s), V) for s in SEEDS[1:]]
        epochs = int(round(np.mean([r["best_epoch"] for r in [best] + more])))
        chosen[model] = dict(lr=lr, wd=wd, epochs=epochs)
        runs += tune + more
        print(f"{model}: chosen lr {lr:g}, wd {wd:g}; best epochs {[r['best_epoch'] for r in [best] + more]} -> {epochs}; "
              f"validation top-1 {[r['metrics']['top1'] for r in [best] + more]}")
    if not val_only:
        T = ns["make_split"]("test")
        for model in NAMES:
            runs += [run(ns, model, dict(seed=s, **chosen[model]), T) for s in SEEDS]
    reference = {}
    for m in ("m1", "m3", "m4", "m5"):                                   # the recorded models this ablation is compared with
        cfg, _ = ns["best_config"](m)
        same = lambda r: r["model"] == m and {k: v for k, v in r["config"].items() if k not in ("seed", "epochs")} == cfg
        reference[m] = {stage: [r["metrics"] for r in sorted(filter(same, ns["load_runs"](stage)), key=lambda r: r["seed"] or 0)]
                        for stage in ("val", "test")}
    return dict(who=who, chosen=chosen, runs=runs, reference=reference)


def ms(vals, d=1, scale=100.0):
    vals = [v * scale for v in vals]
    return f"{st.mean(vals):.{d}f} ± {st.stdev(vals):.{d}f}" if len(vals) > 1 else (f"{vals[0]:.{d}f}" if vals else "–")


def markdown(res):
    runs, ref = res["runs"], res["reference"]
    sel = lambda model, stage: sorted([r for r in runs if r["model"] == model and r["stage"] == stage
                                       and all(r["config"][k] == res["chosen"][model][k] for k in ("lr", "wd"))], key=lambda r: r["seed"])
    get = lambda rs, k: [r["metrics"][k] for r in rs if k in r["metrics"]]
    out = ["# Ablation (d): nonlinearity or objective?", "",
           "_Written by `tools/ablation_d.py` from `optional/ablation_d.json`. Do not edit by hand._", "",
           "All models use descriptions. Numbers are percentages, mean ± std over seeds 0–2 (CCA is deterministic).", "",
           "## Validation top-1 by learning rate and weight decay (seed 0)", "",
           "| model | " + " | ".join(f"lr {lr:g}, wd {wd:g}" for lr in LRS for wd in WDS) + " |", "|---|" + "---|" * 6]
    for model, name in NAMES.items():
        cells = []
        for lr in LRS:
            for wd in WDS:
                r = next(r for r in runs if r["model"] == model and r["stage"] == "val" and r["seed"] == 0
                         and r["config"]["lr"] == lr and r["config"]["wd"] == wd)
                mark = " ✔" if (lr, wd) == (res["chosen"][model]["lr"], res["chosen"][model]["wd"]) else ""
                cells.append(f"{100 * r['metrics']['top1']:.1f} ({r['best_epoch']}){mark}")
        out.append(f"| {name} | " + " | ".join(cells) + " |")
    out += ["", "Best epoch in brackets; ✔ marks the chosen setting.", "", "## Encoders against objective", "",
            "| model | encoders | objective | val top-1 | test top-1 | test P@50 | test R@1 | seen top-1 | epochs | parameters |",
            "|---|---|---|---|---|---|---|---|---|---|"]
    rows = [("PCA + CCA, descriptions", "linear", "CCA", "m1"), ("Linear + InfoNCE", "linear", "InfoNCE", "lin_nce"),
            ("Linear + MSE", "linear", "MSE", "lin_mse"), ("BoW + InfoNCE", "MLP image head, bag-of-words text", "InfoNCE", "m5"),
            ("LSTM + InfoNCE", "MLP image head, LSTM text", "InfoNCE", "m3"), ("LSTM + MSE", "fixed image side, LSTM text", "MSE", "m4")]
    for name, enc, obj, m in rows:
        if m in NAMES:
            v, t = sel(m, "val"), sel(m, "test")
            cells = [ms(get(v, "top1")), ms(get(t, "top1")), ms(get(t, "p50")), ms(get(t, "r1"), 2), ms(get(t, "seen_top1")),
                     str(res["chosen"][m]["epochs"]), f"{v[0]['params']:,}"]
        else:
            v, t = ref[m]["val"], ref[m]["test"]
            g = lambda rs, k: [r[k] for r in rs if k in r]
            cells = [ms(g(v, "top1")), ms(g(t, "top1")), ms(g(t, "p50")), ms(g(t, "r1"), 2), ms(g(t, "seen_top1")), "", ""]
        out.append(f"| {name} | {enc} | {obj} | " + " | ".join(cells) + " |")
    return "\n".join(out) + "\n"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--rerun", action="store_true", help="train and evaluate again instead of reading the saved results")
    ap.add_argument("--val-only", action="store_true", help="with --rerun: stop after the validation stage and write nothing")
    ap.add_argument("--who", default="matt")
    args = ap.parse_args()
    if args.rerun:
        res = experiment(args.who, args.val_only)
        if args.val_only:
            raise SystemExit
        OUT_JSON.write_text(json.dumps(res, separators=(",", ":")))
        OUT_MD.write_text(markdown(res))
    assert OUT_JSON.exists(), "No saved results: run with --rerun."
    print(markdown(json.loads(OUT_JSON.read_text())))
