"""Per-class analysis: the tables and numbers of the report that are not in RESULTS.md or RESULTS_OPTIONAL.md.

    python tools/analysis.py            # from the stored test runs (needs runs/ and the labels in data/xlsa17/)
    python tools/analysis.py --refit    # also the numbers that need the full data and a refit of the CCA models

Prints only; writes nothing. Numbers are percentages unless stated otherwise.

The first part reads the predictions stored in the test run files. The second part (--refit, a few seconds once
the data is downloaded) executes the notebook's own definition cells (data loading, splits, metrics, CCA), never
the cells that train neural models or push. It sets RUN_TEST = True only to read the test split; nothing is
selected with it.
"""

import argparse
import collections
import contextlib
import io
import json
import os
import statistics as st
import sys
from math import comb
from pathlib import Path

import numpy as np
from scipy.io import loadmat

ROOT = Path(__file__).resolve().parent.parent
NAMES = {"m1": "CCA (descriptions)", "m2": "CCA (attributes)", "m3": "LSTM + InfoNCE", "m4": "LSTM + MSE",
         "m5": "BoW + InfoNCE", "m6": "Attribute MLP", "a1": "LSTM + multi-positive"}
ORDER = list(NAMES)
DESC_MODELS, ATTR_MODELS = ["m1", "m3", "m4", "m5", "a1"], ["m2", "m6"]
PAIRS = [("m3", "m6"), ("m4", "m6"), ("m5", "m6"), ("m1", "m2")]      # description model, attribute model


def head(title):
    print(f"\n=== {title}")


def table(header, rows):
    rows = [[str(c) for c in r] for r in rows]
    width = [max(len(r[i]) for r in [header] + rows) for i in range(len(header))]
    for r in [header] + rows:
        print("  " + "  ".join(c.ljust(w) if i == 0 else c.rjust(w) for i, (c, w) in enumerate(zip(r, width))))


def bird(c):
    return c.split(".")[-1].replace("_", " ")


def span(vals, d=1):
    return f"{min(vals):.{d}f}" if max(vals) - min(vals) < 10 ** -d / 2 else f"{min(vals):.{d}f} to {max(vals):.{d}f}"


# ---------------------------------------------------------------------------------------------- stored test runs
runs = [json.loads(p.read_text()) for p in sorted((ROOT / "runs").glob("*.json"))]
runs = [r for r in runs if r.get("protocol") == 2]
TEST = {m: sorted([r for r in runs if r["stage"] == "test" and r["model"] == m], key=lambda r: r["seed"] or 0) for m in ORDER}
for m in ORDER:
    assert len(TEST[m]) == (1 if m in ("m1", "m2") else 3), f"{m}: expected the final test runs in runs/"

cub = ROOT / "data" / "xlsa17" / "data" / "CUB"
assert (cub / "res101.mat").exists(), "The true labels come from data/xlsa17/; run the notebook once to download it."
Y_ALL = loadmat(cub / "res101.mat", squeeze_me=True, variable_names=["labels"])["labels"].astype(np.int64) - 1
CLASSES = [str(c) for c in loadmat(cub / "att_splits.mat", squeeze_me=True, variable_names=["allclasses_names"])["allclasses_names"]]
eval_idx = TEST["m3"][0]["test_outputs"]["eval_idx"]
assert all(r["test_outputs"]["eval_idx"] == eval_idx for m in ORDER for r in TEST[m])
y = Y_ALL[np.array(eval_idx)]
pred = {m: [np.array(r["test_outputs"]["pred"]) for r in TEST[m]] for m in ORDER}
test_classes = sorted(TEST["m3"][0]["per_class_top1"])
pc = {m: np.mean([[r["per_class_top1"][c] for c in test_classes] for r in TEST[m]], axis=0) * 100 for m in ORDER}
print(f"{len(y)} test images, {len(test_classes)} test classes, {sum(len(v) for v in TEST.values())} test runs")

head("Settings chosen on validation")
sys.path.insert(0, str(ROOT / "tools"))
import make_results  # noqa: E402  (the same selection rule as RESULTS.md and the notebook)

val = [r for r in runs if r["stage"] == "val"]
chosen = make_results.val_choice(val)
full = lambda r: r["config"].get("n_desc", 10) == 10 and r["config"].get("img_frac", 1.0) == 1.0
rows, all_tau = [], []
for m in ORDER:
    mine = [r for r in val if r["model"] == m and full(r)]
    picked = sorted([r for r in mine if make_results.config_key(r) == chosen[m]], key=lambda r: r["seed"] or 0)
    seed0 = [100 * r["metrics"]["top1"] for r in mine if r.get("seed") in (None, 0)]
    setting = ", ".join(f"{k}={v:g}" for k, v in json.loads(chosen[m]).items() if k not in ("n_desc", "img_frac"))
    taus = [r["extra"]["final_tau"] for r in TEST[m] if r.get("extra") and r["extra"].get("final_tau")]
    all_tau += taus
    rows.append([NAMES[m], setting, ", ".join(str(r["best_epoch"]) for r in picked) if picked[0].get("best_epoch") else "-",
                 TEST[m][0]["config"].get("epochs", "-"), f"{min(seed0):.1f} to {max(seed0):.1f} ({len(seed0)})",
                 span(taus, 3) if taus else "-"])
table(["Model", "Chosen setting", "Best epochs (seeds 0, 1, 2)", "Refit epochs", "Seed-0 val top-1 over the grid (settings)",
       "Temperature after the test runs"], rows)
for m in ("m1", "m2"):
    at256 = [100 * r["metrics"]["top1"] for r in val if r["model"] == m and r["config"]["pca"] == 256]
    print(f"  {NAMES[m]} at 256 image PCA components: {min(at256):.1f} to {max(at256):.1f} over {len(at256)} settings")
print(f"  temperature over the {len(all_tau)} test runs of the {sum(1 for r in rows if r[-1] != '-')} models that have one: "
      f"{min(all_tau):.3f} to {max(all_tau):.3f}")

head("Ablation (a): multi-positive minus standard InfoNCE, per seed (0 / 1 / 2)")
for key, label in (("top1", "unseen top-1"), ("seen_top1", "seen top-1")):
    d = [100 * (a["metrics"][key] - b["metrics"][key]) for a, b in zip(TEST["a1"], TEST["m3"])]
    print(f"  {label}: " + " / ".join(f"{v:+.1f}" for v in d) + f"   (mean {st.mean(d):+.1f})")
print("  epochs in the final refit:", TEST["m3"][0]["config"]["epochs"], "(standard),", TEST["a1"][0]["config"]["epochs"], "(multi-positive)")

head("Ablation (b): per-class top-1, descriptions against attributes (seed average)")
for d, a in (("m3", "m6"), ("m1", "m2")):
    gap = pc[d] - pc[a]
    print(f"  {NAMES[d]} against {NAMES[a]}: descriptions better on {int((gap > 0).sum())} classes, "
          f"attributes on {int((gap < 0).sum())}, tied on {int((gap == 0).sum())}")
    order = np.argsort(gap)
    rows = [[bird(test_classes[i]), f"{pc[d][i]:.0f}", f"{pc[a][i]:.0f}"] for i in list(order[::-1][:6]) + list(order[:6])]
    table(["Test class (six largest gaps each way)", "Descriptions", "Attributes"], rows)

head("Ablation (b): the test warblers and sparrows (seed average)")
group = np.array([c.split("_")[-1] in ("Warbler", "Sparrow") for c in test_classes])
print(f"  {int(group.sum())} of the {len(test_classes)} test classes are warblers or sparrows")
rows = []
for d, a in (("m3", "m6"), ("m1", "m2")):
    gap = (pc[d] - pc[a])[group]
    rows.append([f"{NAMES[d]} against {NAMES[a]}", int((gap > 0).sum()), int((gap < 0).sum()), int((gap == 0).sum()),
                 f"{pc[d][group].mean():.1f}", f"{pc[a][group].mean():.1f}", f"{pc[d][~group].mean():.1f}", f"{pc[a][~group].mean():.1f}"])
table(["Pair", "Descriptions better", "Attributes better", "Tied", "Descriptions, these classes", "Attributes, these classes",
       "Descriptions, other classes", "Attributes, other classes"], rows)

head("Ablation (b): overlap of errors, in % of the test images")
rows = []
for d, a in PAIRS:
    per_seed = []
    for pd_, pa in zip(pred[d], pred[a]):
        wd, wa = pd_ != y, pa != y
        per_seed.append((100 * np.mean(wd & wa), 100 * np.mean(wd) * np.mean(wa), 100 * (1 - np.mean(wd & wa)),
                         100 * np.mean(wd), 100 * np.mean(wa)))
    cols = list(zip(*per_seed))
    rows.append([f"{NAMES[d]} & {NAMES[a]}", span(cols[3]), span(cols[4]), span(cols[0]), span(cols[1]), span(cols[2])])
table(["Pair (range over seeds)", "Description model wrong", "Attribute model wrong", "Both wrong", "If independent",
       "At least one right"], rows)

head("Per-class accuracy")
for m in ORDER:
    print(f"  {NAMES[m]}: lowest {pc[m].min():.0f}, median {np.median(pc[m]):.0f}, highest {pc[m].max():.0f}")
avg = np.mean([pc[m] for m in ORDER], axis=0)
order = np.argsort(avg)
print("  easiest (mean of the seven models):", ", ".join(f"{bird(test_classes[i])} {avg[i]:.0f}" for i in order[::-1][:3]))
print("  hardest (mean of the seven models):", ", ".join(f"{bird(test_classes[i])} {avg[i]:.0f}" for i in order[:3]))
C = np.corrcoef(np.array([pc[m] for m in ORDER]))
corr = lambda A, B: [C[ORDER.index(p), ORDER.index(q)] for p in A for q in B if p < q or A is not B]
print(f"  correlation of per-class accuracy: two description models {span(corr(DESC_MODELS, DESC_MODELS), 2)}; "
      f"a description and an attribute model {span(corr(DESC_MODELS, ATTR_MODELS), 2)}; "
      f"the two attribute models {span(corr(ATTR_MODELS, ATTR_MODELS), 2)}")

head("Errors that stay in the same family (the predicted and true names end in the same word)")
fam = np.array([c.split("_")[-1] for c in CLASSES])
shares = {m: [100 * np.mean(fam[p[p != y]] == fam[y[p != y]]) for p in pred[m]] for m in ORDER}
for m in ORDER:
    print(f"  {NAMES[m]}: {st.mean(shares[m]):.1f}")
tc = sorted(set(y.tolist()))
chance = 100 * np.mean([(sum(fam[c2] == fam[c] for c2 in tc) - 1) / (len(tc) - 1) for c in y])
print(f"  range over models {span([st.mean(v) for v in shares.values()], 0)}; if errors were spread evenly over the other classes: {chance:.1f}")

head("LSTM + InfoNCE, seed 0: confusions and retrievals")
p0 = pred["m3"][0]
conf = collections.Counter((int(t), int(p)) for t, p in zip(y, p0) if t != p)
table(["True class", "Predicted as", "Images", "Of"],
      [[bird(CLASSES[t]), bird(CLASSES[p]), n, int((y == t).sum())] for (t, p), n in conf.most_common(5)])
cls = lambda name: next(i for i, c in enumerate(CLASSES) if c.endswith(name))
ww, bw = cls("Wilson_Warbler"), cls("Blue_winged_Warbler")
print(f"  Wilson Warbler labelled as Blue-winged Warbler: {conf[(ww, bw)]} of {int((y == ww).sum())} images")
hits = collections.Counter(sum(path.split("/")[0] == c for path in paths) for c, paths in TEST["m3"][0]["test_outputs"]["top5"].items())
print(f"  classes with five of five retrieved images correct: {hits[5]}; with none correct: {hits[0]}")
yhb, so = cls("Yellow_headed_Blackbird"), cls("Scott_Oriole")
print(f"  Attribute MLP, seed 0: Yellow-headed Blackbird labelled as Scott Oriole in {100 * np.mean(pred['m6'][0][y == yhb] == so):.0f}% of its images")

# ---------------------------------------------------------------------------------------------- data and CCA refits
ap = argparse.ArgumentParser()
ap.add_argument("--refit", action="store_true", help="also compute the numbers that need the full data and a refit of the CCA models")
if not ap.parse_args().refit:
    print("\nRun with --refit for the data statistics, the reference values and the CCA checks.")
    raise SystemExit

os.chdir(ROOT)
nb = json.loads((ROOT / "project4.ipynb").read_text())
ns, code_cells = {}, []
for cell in nb["cells"]:
    text = "".join(cell["source"])
    if cell["cell_type"] == "markdown" and text.startswith("## 7."):
        break                                              # stop before the neural training code
    if cell["cell_type"] == "code":
        code_cells.append(text)
exec(code_cells[0], ns)                                    # CONFIG
ns.update(RUN_TEST=True, PUSH=False, WHO="analysis")
for text in code_cells[1:]:
    with contextlib.redirect_stdout(io.StringIO()):
        exec(text, ns)
Y, X = ns["Y_ALL"], ns["X_ALL"]
V, T = ns["make_split"]("val"), ns["make_split"]("test")
assert np.array_equal(Y[T["eval_idx"]], y)

head("Data")
lens = np.array([len(s) for image in ns["TOKENS"] for s in image])
print(f"  {len(Y)} images, {len(lens)} descriptions; longer than 30 words: {100 * np.mean(lens > 30):.2f}%")
for name, sp in (("model selection", V), ("final evaluation", T)):
    sents, _ = ns["all_sentences"](sp["fit_idx"])
    vocab = ns["build_vocab"](sents)
    words = [w for s in ns["all_sentences"](sp["eval_idx"])[0] for w in s]
    _, svd, _ = ns["text_features"](sp)
    print(f"  {name}: {len(sp['fit_idx'])} fitting images, {len(sp['eval_idx'])} evaluation images, vocabulary {len(vocab) + 2}, "
          f"unknown word occurrences in the evaluation descriptions {100 * np.mean([w not in vocab for w in words]):.2f}%, "
          f"{10 * len(sp['eval_idx']) / len(sp['eval_c']):.0f} sentences per evaluation class, "
          f"variance kept by the truncated SVD {100 * svd.explained_variance_ratio_.sum():.1f}%")

head("Reference values for the metrics")
for name, idx in (("validation", V["eval_idx"]), ("test", T["eval_idx"])):
    n = collections.Counter(Y[idx].tolist())
    sizes = np.array(list(n.values()))
    ref = [100 * np.mean([min(K / n[c], 1) for c in Y[idx]]) for K in (1, 5, 10)]
    print(f"  {name}: highest possible P@50 {100 * np.mean(np.minimum(sizes, 50) / 50):.1f}; Recall@1/5/10 chance "
          + " / ".join(f"{100 * K / len(idx):.3f}" for K in (1, 5, 10))
          + "; right species in random order " + " / ".join(f"{v:.2f}" for v in ref))

head("Same-species images in a batch of 256")
for name, idx in (("model selection, 100 classes", V["fit_idx"]), ("final refit, 150 classes", T["fit_idx"])):
    n, N = collections.Counter(Y[idx].tolist()), len(idx)
    others = np.mean([255 * (n[c] - 1) / (N - 1) for c in Y[idx]])
    none = np.mean([comb(N - n[c], 255) / comb(N - 1, 255) for c in Y[idx]])
    print(f"  {name}: {others:.1f} other images of the same species on average, {100 * others / 255:.2f}% of the negatives; "
          f"{100 * none:.0f}% of images have none, so {100 * (1 - none):.0f}% have at least one")

head("CCA checks")
unit = lambda a: a / np.linalg.norm(a, axis=1, keepdims=True)
for cfg in (dict(pca=256, k=99, reg=0.001), dict(pca=256, k=32, reg=0.7)):
    out = ns["run_cca"]("m2", cfg, V)
    emb_img, protos = out["embed"]
    F = V["fit_idx"]
    acc = ns["per_class_top1"](emb_img(F), Y[F], protos(F, V["fit_c"]), V["fit_c"])[0]
    print(f"  CCA (attributes), k = {cfg['k']}, r = {cfg['reg']}: {100 * acc:.1f} on its own training images, {100 * out['metrics']['top1']:.1f} on validation")
pca = ns["image_pca"](T, 256)
tfidf, svd, T_fit = ns["text_features"](T)
sents, owner = ns["all_sentences"](T["fit_idx"])
ma, mb, Wa, Wb, _ = ns["reg_cca"](pca.transform(X[T["fit_idx"]])[owner].astype(np.float64), T_fit.astype(np.float64), 64, 0.1)
E = T["eval_idx"]
img = unit((pca.transform(X[E]) - ma) @ Wa)
es, eo = ns["all_sentences"](E)
sen = unit((svd.transform(tfidf.transform(es)) - mb) @ Wb)
own = right = 0
for s in range(0, len(sen), 4096):
    top = (sen[s:s + 4096] @ img.T).argmax(1)
    own += int((top == eo[s:s + 4096]).sum())
    right += int((Y[E][top] == Y[E][eo[s:s + 4096]]).sum())
print(f"  CCA (descriptions), single-sentence queries on test: the top image is the sentence's own image {100 * own / len(sen):.2f}, "
      f"an image of the right species {100 * right / len(sen):.1f}")

head("Largest attributes of one class")
candidates = [ROOT / "data" / "CUB_200_2011" / "attributes.txt", ROOT / "data" / "attributes.txt",
              ROOT / "data" / "CUB_200_2011" / "CUB_200_2011" / "attributes" / "attributes.txt"]
names_file = next((p for p in candidates if p.exists()), None)
if names_file is not None:
    names_text = names_file.read_text()
else:
    # The notebook unpacks only the photographs of the CUB archive. attributes.txt is the first entry of that
    # archive, so we read it from the start of the download and stop there (a few kilobytes, not the whole
    # 1.1 GB). Nothing is saved. curl is used since the Caltech server refuses Python's downloader (403).
    import subprocess
    import tarfile
    names_text = None
    try:
        curl = subprocess.Popen(["curl", "-L", "--fail", "-sS", "--max-time", "60", ns["CUB_URL"]],
                                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        try:
            with tarfile.open(fileobj=curl.stdout, mode="r|gz") as archive:
                first = archive.next()
                if first is not None and first.name == "attributes.txt":
                    names_text = archive.extractfile(first).read().decode()
        finally:
            curl.kill()
            curl.wait()
    except Exception as error:
        print(f"  could not read the attribute names from the CUB archive: {error}")
    if names_text is not None:
        print("  (attribute names read from the first entry of the CUB archive)")
if names_text is None:
    print("  skipped: put attributes.txt (at the top level of the CUB archive) in data/CUB_200_2011/ to print this")
else:
    attribute_names = [line.strip().split(" ", 1)[1] for line in names_text.splitlines() if line.strip()]
    assert len(attribute_names) == ns["ATT"].shape[1]
    top = np.argsort(-ns["ATT"][cls("Yellow_headed_Blackbird")])[:8]
    print("  Yellow-headed Blackbird, eight largest entries of its attribute vector: " + ", ".join(attribute_names[i] for i in top))
