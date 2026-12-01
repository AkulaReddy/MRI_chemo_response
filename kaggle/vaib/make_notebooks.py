"""Generates the branch-`vaib` Kaggle notebooks in this folder (the team's kaggle/*.ipynb are untouched).

    python kaggle/vaib/make_notebooks.py

Run order: step1 (x3 cohorts) -> step2 (x3) -> step3 -> step4 -> step5; step0 is an optional quick check.
step0 and step1 are self-contained (no repo, no secret). step2-5 need the repo code, either cloned from GitHub at
branch `vaib` with the GITHUB_TOKEN Kaggle secret, or from an attached code Dataset (zip of the repo; see
kaggle/vaib/README.md), because the repository is private.
"""
import importlib.util
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("team_nb", HERE.parent / "make_notebooks.py")
team = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(team)
md, code, notebook = team.md, team.code, team.notebook
BRANCH = "vaib"
ROOT = HERE.parents[1]

SETUP = r'''# ==== SETUP (do not edit): get the repo code, install requirements ====
import base64, json, os, shutil, subprocess, sys
if PERSON not in ("A", "B", "C"):           # only names the results folder
    PERSON = "vaib"
    print('PERSON not set: results go to results/vaib/ (set PERSON = "A", "B" or "C" to change)')
_tok = None
try:
    from kaggle_secrets import UserSecretsClient
    _tok = UserSecretsClient().get_secret("GITHUB_TOKEN")
except Exception as e:
    print("no GITHUB_TOKEN secret attached to this notebook (fine if the mnj-code-vaib Dataset is attached):",
          type(e).__name__)

def git(*args, cwd="/tmp/repo"):
    """git with the token as a one-off header (never stored in .git/config or the output)."""
    if not _tok:
        raise RuntimeError("no GITHUB_TOKEN secret: git push/pull is not available")
    hdr = "Authorization: Basic " + base64.b64encode(f"x-access-token:{_tok}".encode()).decode()
    r = subprocess.run(["git", "-c", f"http.extraHeader={hdr}", *args], cwd=cwd, capture_output=True, text=True)
    out = (r.stdout + r.stderr).replace(_tok, "***")
    if r.returncode:
        raise RuntimeError(f"git {args[0]} failed:\n{out}")
    return out

shutil.rmtree("/tmp/repo", ignore_errors=True)
if _tok:                                    # 1) clone the branch from GitHub
    git("clone", "--quiet", "--depth", "1", "--branch", GIT_TAG, f"https://github.com/{REPO}.git", "/tmp/repo", cwd="/tmp")
    print("code: GitHub", REPO, GIT_TAG, git("log", "-1", "--format=%h %s"))
else:                                       # 2) or a code Dataset (zip of the repo) attached as input
    import glob, zipfile
    hits = [h for d in range(1, 8) for h in glob.glob("/kaggle/input/" + "*/" * d + "src/vitonly/__init__.py")]
    zips = [z for d in range(1, 6) for z in glob.glob("/kaggle/input/" + "*/" * d + "mnj-code-vaib*.zip")]
    if not hits and zips:                   # Kaggle kept the uploaded zip as a file: unpack it
        zipfile.ZipFile(zips[0]).extractall("/tmp/code_zip")
        hits = glob.glob("/tmp/code_zip/**/src/vitonly/__init__.py", recursive=True)
    if not hits:
        print("attached inputs:")
        for root, dirs, files in os.walk("/kaggle/input"):
            if root.count("/") <= 5:
                print("  ", root, dirs[:6], files[:4])
            else:
                dirs[:] = []
        raise SystemExit(
            "\nThe notebook can't find the project code. Do ONE of these, then Run All again:\n"
            "  (a) Add-ons -> Secrets -> add GITHUB_TOKEN (a GitHub token with access to the repo) and switch it ON\n"
            "      for this notebook, or\n"
            "  (b) + Add Input -> Datasets -> Your Datasets -> mnj-code-vaib (made by uploading mnj-code-vaib.zip).")
    code_root = os.path.dirname(os.path.dirname(os.path.dirname(hits[0])))
    shutil.copytree(code_root, "/tmp/repo")
    print("code: attached Dataset", code_root)
os.chdir("/tmp/repo")
sys.path.insert(0, "/tmp/repo")         # so `from src...` works in this kernel
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r", "requirements-kaggle.txt"], check=True)
import torch; print("torch", torch.__version__, "| GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none")
'''


def params(extra):
    return code(f'''# ==== PARAMETERS (edit these) ====
REPO = "{team.REPO_SLUG}"
GIT_TAG = "{BRANCH}"           # branch (or tag) to clone
PERSON = ""               # optional: "A", "B" or "C" -> results/<PERSON>/ (empty -> results/vaib/)
''' + extra)


PUSH = r'''# ==== PUSH the small result files to the vaib branch (results/<PERSON>/...) ====
if PUSH_RESULTS and not _tok:
    print("PUSH_RESULTS needs the GITHUB_TOKEN secret; download results/ from the Output tab instead")
elif PUSH_RESULTS:
    git("config", "user.name", f"Person {PERSON} (Kaggle)")
    git("config", "user.email", "kaggle@users.noreply.github.com")
    for attempt in range(3):
        git("fetch", "--quiet", "--depth", "1", "origin", f"+refs/heads/{GIT_TAG}:refs/remotes/origin/{GIT_TAG}")
        git("checkout", "--quiet", "-f", "-B", GIT_TAG, f"origin/{GIT_TAG}")
        shutil.copytree(f"/kaggle/working/results/{PERSON}", f"results/{PERSON}", dirs_exist_ok=True)
        git("add", f"results/{PERSON}")
        print(git("commit", "-m", f"results: {PERSON} {NOTEBOOK_NAME} ({GIT_TAG})"))
        try:
            git("push", "--quiet", "origin", GIT_TAG); print("pushed to", GIT_TAG); break
        except RuntimeError as e:
            print(f"push attempt {attempt + 1} failed:", e)
    else:
        print("NOT pushed: download results/ from the Output tab")
'''

# --------------------------------------------------------------------------------------------- 00
NB00 = [
    md("""# Step 0 (optional): is BreastDCEDL downloadable? Download, verify, look inside (CPU, ~5 min)
**Self-contained:** no repo and no GitHub secret. Session options: Accelerator **None**, Internet **ON**.

What it shows:
1. The data is open on Zenodo (record 18114231, CC BY-NC 4.0, no login). It downloads with parallel byte ranges,
   and each file is checked against its published md5. Zenodo sometimes returns short or `504` responses, so
   parts are size-checked and resumed.
2. What one patient looks like: one 3D NIfTI per DCE phase, raw float64 scanner values, and the tumour mask.
3. How a 3D scan becomes the 2D RGB slices the ViT sees, and why the original joint 99.5th-percentile clipping
   saturates the tumour.

`WHAT = "demo"` (55 MB, a 7-patient sample) is enough to answer the question. **This is not the training data:**
the full dataset is downloaded by `step1a/1b/1c_download_*.ipynb`."""),
    code('''WHAT = "demo"      # "demo" (55 MB) | "ispy1" (1.25 GB) | "ispy2" (13.6 GB) | "duke" (8.6 GB)
PARTS = 8          # parallel connections
PID = None         # a patient to inspect, or None = first I-SPY patient found
'''),
    code(r'''import hashlib, os, subprocess, sys, tarfile, time
from concurrent.futures import ThreadPoolExecutor
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "nibabel"], check=True)
import numpy as np, pandas as pd, nibabel as nib, matplotlib.pyplot as plt

BASE = "https://zenodo.org/records/18114231/files"
FILES = {   # name, exact size (bytes), md5 (from https://zenodo.org/api/records/18114231)
    "meta":  ("BreastDCEDL_metadata_min_crop.csv", 339901, "d58b84d0f343b4b8338cbb222e6dda08"),
    "demo":  ("BreastDCEDL_demo_data.tar.gz", 54838099, "5b7d8701309c2c3807f8d126f7ddcede"),
    "ispy1": ("BreastDCEDL_ISPY1_min_crop.tar.gz", 1252209311, "d2d2630940a861819e6a385877f45ba5"),
    "ispy2": ("BreastDCEDL_ISPY2_min_crop.tar.gz", 13634158199, "2f1a00310bd00d344664319fb7bd679c"),
    "duke":  ("BreastDCEDL_DUKE_min_crop.tar.gz", 8643461864, "16e6c752b9679138e88c188d7a01895f"),
}
OUT = "/kaggle/working" if os.path.isdir("/kaggle/working") else os.getcwd()

def md5sum(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()

def download(key):
    name, size, md5 = FILES[key]
    out = os.path.join(OUT, name)
    if os.path.exists(out) and os.path.getsize(out) == size and md5sum(out) == md5:
        print(f"{name}: already here, md5 OK"); return out
    url, step, t = f"{BASE}/{name}?download=1", -(-size // PARTS), time.time()
    def part(i):
        a, b = i * step, min(size, (i + 1) * step) - 1
        p = f"{out}.part{i}"
        for attempt in range(60):          # resume until the part has exactly the right size
            have = os.path.getsize(p) if os.path.exists(p) else 0
            if have >= b - a + 1:
                return
            subprocess.run(["curl", "-sL", "--fail", "-m", "600", "-r", f"{a + have}-{b}", url], stdout=open(p, "ab"))
            time.sleep(min(30, 2 * attempt))
        raise RuntimeError(f"part {i} did not complete")
    with ThreadPoolExecutor(PARTS) as ex:
        list(ex.map(part, range(PARTS)))
    with open(out, "wb") as f:
        for i in range(PARTS):
            with open(f"{out}.part{i}", "rb") as p:
                while (b := p.read(1 << 24)):
                    f.write(b)
            os.remove(f"{out}.part{i}")
    dt = time.time() - t
    ok = md5sum(out) == md5
    print(f"{name}: {size / 1e6:.1f} MB in {dt:.0f} s = {size / 1e6 / dt:.2f} MB/s, md5 {'OK' if ok else 'MISMATCH'}")
    assert ok, "md5 mismatch: delete the file and rerun"
    return out

META = pd.read_csv(download("meta")).set_index("pid", drop=False)
ARCHIVE = download(WHAT)
'''),
    md("""## The archive: one 3D NIfTI file per DCE phase, plus a tumour mask (I-SPY) per patient
Only the three phases used for the model are shipped: pre-contrast, early and late post-contrast. Their indices
are the CSV columns `pre`, `post_early` and `post_late`."""),
    code(r'''import re
DATA = os.path.join(OUT, "extracted"); os.makedirs(DATA, exist_ok=True)
with tarfile.open(ARCHIVE) as tf:
    members = [m for m in tf.getmembers() if m.name.endswith(".nii.gz")]
    if WHAT == "demo" or not os.listdir(DATA):
        tf.extractall(DATA, members=members if WHAT == "demo" else members[:60])   # full cohorts: a few patients
rx = re.compile(r"^(?P<pid>.+?)_(?P<ds>spy1|spy2|duke)(?:_vis\d)?(?:_dce)?_a(?:qc|cq)_?(?P<k>\d+)\.nii\.gz$")
rows = []
for root, _, files in os.walk(DATA):
    for f in files:
        m = rx.match(f)
        if m: rows.append({"pid": m["pid"], "cohort": m["ds"], "phase": int(m["k"]), "file": os.path.join(root, f)})
        elif f.endswith("_mask.nii.gz"): rows.append({"pid": f.split("_spy")[0], "cohort": "mask", "phase": -1, "file": os.path.join(root, f)})
files = pd.DataFrame(rows)
print(f"{len(members)} NIfTI files in the archive; extracted {len(files)}")
display(files[files.phase >= 0].groupby(["cohort", "pid"]).phase.apply(sorted).to_frame("phases shipped"))
cols = ["dataset", "pCR", "HR", "HER2", "age", "n_xy", "n_z", "xy_spacing", "slice_thick", "pre", "post_early", "post_late",
        "mask_start", "mask_end", "sraw", "eraw", "scol", "ecol", "test"]
display(META.loc[[p for p in files.pid.unique() if p in META.index], cols])
'''),
    md("""## One patient: shapes, raw values, real voxel size
- Arrays are `(slices, 256, 256)` float64 with raw scanner values. Nothing is normalised.
- The NIfTI header spacing says 1 mm, which is wrong. The real in-plane pixel size (`xy_spacing`) and slice
  thickness (`slice_thick`) come from the CSV.
- The `test` column is the split: 0 train, 2 validation, 1 test."""),
    code(r'''pids = [p for p in files[files.cohort.isin(["spy1", "spy2"])].pid.unique()] or list(files.pid.unique())
PID = PID or pids[0]
r = META.loc[PID]
ph = files[(files.pid == PID) & (files.phase >= 0)].set_index("phase").file
use = [int(r.pre), int(r.post_early), int(r.post_late)]
use = [k if k in ph.index else sorted(ph.index)[min(i, len(ph) - 1)] for i, k in enumerate(use)]
vols = [nib.load(ph[k]).get_fdata(dtype=np.float32) for k in use]
mf = files[(files.pid == PID) & (files.phase == -1)].file
mask = nib.load(mf.iloc[0]).get_fdata().astype(np.uint8) if len(mf) else None
img = nib.load(ph[use[0]])
print(f"{PID}: pCR = {r.pCR}, split = {({0: 'train', 1: 'test', 2: 'val'})[int(r.test)]}")
print("shape (slices, rows, cols):", vols[0].shape, "| dtype on disk:", img.header.get_data_dtype(),
      "| header spacing:", img.header.get_zooms(), "<- wrong; CSV:", r.xy_spacing, "mm in-plane,", r.slice_thick, "mm slices")
for name, v in zip(("pre", "early", "late"), vols):
    print(f"  {name:5s} min {v.min():8.1f}  median {np.median(v):8.1f}  99.5th pct {np.percentile(v, 99.5):8.1f}  max {v.max():8.1f}")
if mask is not None:
    z = np.flatnonzero(mask.any((1, 2)))
    z0, z1 = z.min(), z.max() + 1
    yy, xx = np.nonzero(mask.any(0))
    box = (yy.min(), yy.max() + 1, xx.min(), xx.max() + 1)
else:   # Duke: boxes only. The CSV box is in the original n_xy image (see docs/02_data/challenges.md); fine when n_xy == 256
    z0, z1, box = int(r.mask_start), int(r.mask_end), (int(r.sraw), int(r.eraw), int(r.scol), int(r.ecol))
print(f"tumour: slices {z0}-{z1} of {vols[0].shape[0]}, box rows {box[0]}-{box[1]} cols {box[2]}-{box[3]}")
'''),
    md("""## The 3D volume is a stack of 2D slices. The tumour spans a range of them (red titles)."""),
    code(r'''zs = np.unique(np.linspace(0, vols[1].shape[0] - 1, 8).round().astype(int))
fig, ax = plt.subplots(1, len(zs), figsize=(2.2 * len(zs), 2.6))
for a, z in zip(ax, zs):
    a.imshow(vols[1][z], cmap="gray", vmax=np.percentile(vols[1], 99.5)); a.axis("off")
    a.set_title(f"slice {z}", color="red" if z0 <= z < z1 else "black", fontsize=8)
plt.suptitle("early post-contrast volume"); plt.tight_layout(); plt.show()

zm = (z0 + z1) // 2
fig, ax = plt.subplots(1, 4, figsize=(13, 3.4))
for a, v, n in zip(ax, vols, ("pre-contrast", "early post", "late post")):
    a.imshow(v[zm], cmap="gray", vmax=np.percentile(vols[1], 99.5)); a.set_title(n); a.axis("off")
    if mask is not None: a.contour(mask[zm], levels=[0.5], colors="r", linewidths=0.6)
sel = mask[z0:z1] > 0 if mask is not None else np.s_[:, box[0]:box[1], box[2]:box[3]]
curve = [v[z0:z1][sel].mean() for v in vols]
ax[3].plot(["pre", "early", "late"], curve, "o-"); ax[3].set_title("mean tumour intensity (DCE curve)")
plt.tight_layout(); plt.show()
print("enhancement: early/pre = %.2f, late/early = %.2f (<1 washout, ~1 plateau, >1 persistent)" % (curve[1] / curve[0], curve[2] / curve[1]))
'''),
    md("""## 3D -> 2D RGB, as the ViT pipeline does it, and the saturation problem
The original (v1) pipeline puts R = pre, G = early and B = late. It clips all three phases **jointly** at the
volume's 0.5 / 99.5 percentiles and stores the result as uint8. Each tumour slice becomes one 2D RGB image, which
is cropped to 240 px around the tumour box (224 px at the network input).

Enhancing tumour is among the brightest tissue in a tumour-centred crop, so a large share of it sits **above**
the 99.5th percentile and is stored as 255. Washout vs persistent enhancement (G vs B) and internal texture are
then lost. On the demo archive, 48-96% of the I-SPY1 tumour-mask voxels were clipped this way."""),
    code(r'''stack = np.stack(vols, -1)
lo, hi = np.percentile(stack.reshape(-1)[::4], [0.5, 99.5])
rgb = np.clip((stack - lo) / (hi - lo), 0, 1)
tum = stack[z0:z1][sel] if mask is not None else stack[z0:z1, box[0]:box[1], box[2]:box[3]].reshape(-1, 3)
print("tumour voxels clipped at the v1 ceiling: pre %.0f%%, early %.0f%%, late %.0f%%" % tuple(100 * (tum > hi).mean(0)))
cy, cx = (box[0] + box[1]) // 2, (box[2] + box[3]) // 2
def win(a, side):
    y0 = int(np.clip(cy - side // 2, 0, a.shape[0] - side)); x0 = int(np.clip(cx - side // 2, 0, a.shape[1] - side))
    return a[y0:y0 + side, x0:x0 + side]
side_t = int(np.clip(1.6 * max(box[1] - box[0], box[3] - box[2]), 64, 256))
p999 = np.percentile(stack.reshape(-1)[::4], 99.9)
fig, ax = plt.subplots(1, 4, figsize=(14, 3.6))
ax[0].imshow(rgb[zm]); ax[0].set_title("RGB = pre/early/late, v1 clip")
ax[1].imshow(win(rgb[zm], 224)); ax[1].set_title("224 px around the tumour (v1 input)")
ax[2].imshow(win(rgb[zm], side_t)); ax[2].set_title(f"tumour zoom ({side_t} px -> 224)")
ax[3].imshow(win(np.clip((stack[zm] - lo) / (p999 - lo), 0, 1), side_t)); ax[3].set_title("zoom, 99.9th pct ceiling")
for a in ax: a.axis("off")
plt.tight_layout(); plt.show()
print(f"{z1 - z0} tumour slices -> {z1 - z0} 2D RGB images for this patient; the patient's label (pCR) is shared by all of them")
'''),
]

# --------------------------------------------------------------------------------------------- step 1
_DL = (ROOT / "scripts" / "download_breastdcedl.py").read_text().split('\nif __name__ == "__main__":')[0]
NB_STEP1 = [
    md("""# Step 1: download the FULL BreastDCEDL dataset into Kaggle (CPU, no GPU, no secret)
All 2,070 patients from Zenodo record 18114231 (CC BY-NC 4.0, no login): I-SPY1 172, I-SPY2 982, Duke 916.
A Kaggle notebook can save at most 20 GB of output, and the full set is 23.85 GB. So run this notebook
**three times**, once per cohort; the three Datasets attached together are the full dataset.

| run | `COHORT` | files | size | time (~1-3 MB/s) | save the output as Dataset |
|---|---|---|---|---|---|
| 1 | `"ispy1"` | I-SPY1 archive + metadata CSV + authors' ViT weights | 1.6 GB | ~15-30 min | **`mnj-raw-ispy1`** |
| 2 | `"ispy2"` | I-SPY2 archive (982 patients) | 13.6 GB | ~2-4 h | **`mnj-raw-ispy2`** |
| 3 | `"duke"` | Duke archive (916 patients) | 8.6 GB | ~1.5-3 h | **`mnj-raw-duke`** |

How to run:
1. Kaggle -> **Create -> New Notebook -> File -> Import Notebook** -> upload this `.ipynb`.
2. Session options (right panel): **Accelerator None**, **Internet ON** (needs a phone-verified account).
3. Set `COHORT` below, then **Save Version -> Save & Run All (Commit)**. It keeps running with the browser closed.
4. When the version has finished: open it -> **Output** tab -> check the log ends with `ALL MD5 OK` ->
   **New Dataset** -> name from the table -> Private. You can do the three runs in parallel.
5. If a run stops at Kaggle's 12 h limit, run it again. Finished files are skipped, but parts are not kept
   between sessions, so a very slow I-SPY2 run starts over. That is rare at Kaggle speeds.

If your teammates already made `mnj-raw-ispy1/-ispy2/-duke`, ask them to share those instead (same files)."""),
    code('''COHORT = "ispy1"     # "ispy1", then "ispy2", then "duke" (one per run)
PARTS = 8            # parallel connections to Zenodo
'''),
    code(_DL),
    code('''files = {"ispy1": ["ispy1", "meta", "models"], "ispy2": ["ispy2"], "duke": ["duke"]}[COHORT]
ok = main(["--out", "/kaggle/working" if os.path.isdir("/kaggle/working") else "BreastDCEDL", "--files", *files,
           "--parts", str(PARTS)])
assert ok, "some files are incomplete: run the notebook again"
print(f"next: save this output as the Dataset mnj-raw-{COHORT}")
'''),
]

# --------------------------------------------------------------------------------------------- 01
NB01 = [
    md("""# Step 3: input diagnostics on the full dataset: what does the ViT actually see? (CPU, ~15 min)
1. Session options: Accelerator **None**, Internet **ON**, secret `GITHUB_TOKEN` (or attach the code Dataset).
2. **+ Add Input**: `mnj-cache2-ispy1`, `mnj-cache2-ispy2`, `mnj-cache2-duke` (from step 2). The team's v1 caches
   `mnj-cache-*` also work, and attaching both lets you compare.

Measures, on **training patients only**:
- **Saturation:** how much of the tumour is clipped to white by the v1 joint 99.5th-percentile scaling, and by
  each alternative normalisation (v2 caches are exact; on v1 the clipped part is already gone).
- **Tumour size in the input:** the share of the 224 px input width that the tumour box takes, per crop.
- **Gallery:** the same slices under every normalisation, pCR vs non-pCR.
- **Is there signal at all?** Hand-crafted tumour enhancement features (no deep learning) -> logistic regression:
  5-fold CV AUC on train and AUC on val. The `cohort_only` row is the AUC you get for free from cohort pCR rates."""),
    params('''N_PER_COHORT = 80        # training patients per cohort for the saturation / size statistics
PREFER = "v2"            # cache format to use when both are attached
'''),
    code(SETUP),
    code(r'''import numpy as np, pandas as pd, matplotlib.pyplot as plt
from pathlib import Path
from src.data.metadata import patient_table
from src.vitonly.slabs import find_caches, load_slab
from src.vitonly.norms import NORMS, CROPS
from src.vitonly.diagnostics import saturation, v1_clipped, tumor_fraction, gallery
from src.vitonly.kinetics import kinetic_features, FEATURES
from src.vitonly.probe import score
caches = find_caches(["/kaggle/input", "/kaggle/working"], PREFER)
fmts = {c: json.load(open(Path(d) / "cache_meta.json")).get("format", "v1") for c, d in caches.items()}
print({c: (d, fmts[c]) for c, d in caches.items()})
cohorts = [c for c in ("ispy1", "ispy2", "duke") if c in caches]
train = patient_table(["train"], cohorts, cache_dirs=caches)
val = patient_table(["val"], cohorts, cache_dirs=caches)
print(f"train {len(train)}, val {len(val)}")
'''),
    md("## 1. Saturation inside the tumour and tumour size in the input"),
    code(r'''rows = []
for c in cohorts:
    for r in train[train.cohort == c].sample(min(N_PER_COHORT, (train.cohort == c).sum()), random_state=0).itertuples():
        s = load_slab(Path(caches[c]) / f"{r.pid}.npz")
        sat = saturation(s)
        rows.append({"cohort": c, "pid": r.pid, "pCR": r.pCR, "v1_clipped": float(v1_clipped(s)[1:].max()),
                     **{n: float(sat[n][1:].max()) for n in NORMS},
                     **{f"size_{k}": v for k, v in tumor_fraction(s, r.xy_spacing).items()}})
diag = pd.DataFrame(rows)
print("fraction of tumour pixels saturated (worst of early/late channel), mean per cohort; cache:", fmts)
display(diag.groupby("cohort")[["v1_clipped", *NORMS]].mean().round(3))
print("share of the 224 px input width taken by the tumour box, mean per cohort")
display(diag.groupby("cohort")[[f"size_{k}" for k in CROPS]].mean().round(2))
fig, ax = plt.subplots(1, 2, figsize=(13, 3.5))
diag.groupby("cohort")[["v1_clipped", *NORMS]].mean().T.plot.bar(ax=ax[0]); ax[0].set_title("tumour pixels saturated")
diag.groupby("cohort")[[f"size_{k}" for k in CROPS]].mean().T.plot.bar(ax=ax[1]); ax[1].set_title("tumour share of input width")
plt.tight_layout(); plt.show()
if "v1" in fmts.values():
    print("NOTE: on v1 caches only `v1_clipped` measures the loss; other columns can't see what v1 already clipped.")
'''),
    md("## 2. Gallery: the same middle-tumour slice under every normalisation (tumour crop, mask in white)"),
    code(r'''for c in cohorts:
    t = train[train.cohort == c]
    pick = pd.concat([g.sample(min(2, len(g)), random_state=1) for _, g in t.groupby("pCR")])
    fig, axes = plt.subplots(len(pick), len(NORMS), figsize=(1.9 * len(NORMS), 2.0 * len(pick)), squeeze=False)
    for row, r in zip(axes, pick.itertuples()):
        gallery(row, load_slab(Path(caches[c]) / f"{r.pid}.npz"), r.xy_spacing, NORMS, "tumor")
        row[0].set_title(f"{r.pid} pCR={int(r.pCR)}", fontsize=7, loc="left")
    for a, n in zip(axes[-1], NORMS): a.set_xlabel(n); a.axis("on"); a.set_xticks([]); a.set_yticks([])
    plt.suptitle(f"{c} ({fmts[c]} cache): " + " | ".join(NORMS), fontsize=8); plt.tight_layout(); plt.show()
'''),
    md("""## 3. Is there pCR signal in the images without deep learning?
Tumour ROI = voxels in the tumour box with percent enhancement >= 70% (the I-SPY functional tumour volume rule),
the same rule for every cohort. Features: functional tumour volume, PE and SER statistics, washout/plateau/
persistent fractions, relative intensities (16 in total)."""),
    code(r'''table = pd.concat([train, val]).reset_index(drop=True)
is_train = np.r_[np.ones(len(train), bool), np.zeros(len(val), bool)]
X = np.stack([kinetic_features(load_slab(Path(caches[r.cohort]) / f"{r.pid}.npz"), r.xy_spacing, r.slice_thick)
              for r in table.itertuples()])
y, coh = table.pCR.to_numpy(float), table.cohort.to_numpy(str)
res = {}
for name, F in (("kinetic_handcrafted", np.nan_to_num(X)), ("cohort_only", pd.get_dummies(pd.Series(coh)).to_numpy(float)),
                ("kinetic + cohort", np.c_[np.nan_to_num(X), pd.get_dummies(pd.Series(coh)).to_numpy(float)])):
    res[name] = score(F, y, coh, is_train)[0]
display(pd.DataFrame(res).T[["cv_auc", "cv_auc_sd", "val_auc", "val_ci_lo", "val_ci_hi", "val_auc_within",
                             *[f"val_auc_{c}" for c in cohorts]]].round(3))
from sklearn.metrics import roc_auc_score
tr = is_train
print("single-feature AUC on train (>0.5: higher in pCR):")
display(pd.Series({f: roc_auc_score(y[tr], np.nan_to_num(X[tr, j])) for j, f in enumerate(FEATURES)}).round(3).sort_values())
print("Reference: the old B3 ViT reached val AUC 0.530; clinical-only LR (B0) 0.639.")
'''),
]

# --------------------------------------------------------------------------------------------- 02
NB02 = [
    md("""# Step 2: build the training cache from the full raw dataset (CPU, ~20-60 min per cohort, run x3)
Why: the v1 cache stored uint8 clipped at the volume's 99.5th percentile, which saturates much of the tumour,
and it fixes one normalisation. v2 stores the raw values (float16) of the tumour slices, the full 256 plane and
whole-volume statistics. Every normalisation can then be chosen at training time without a rebuild. Only
pCR-labeled patients (1,452 of 2,070) are written by default. The other 618, mostly Duke, have no pCR outcome,
so they can be neither trained on nor scored; `ALL_PATIENTS = True` includes them anyway.

1. Session options: Accelerator **None**, Internet **ON**, secret `GITHUB_TOKEN` (or attach the code Dataset).
2. **+ Add Input** -> the raw Dataset of the cohort from step 1 (`mnj-raw-ispy1`, `mnj-raw-ispy2` or `mnj-raw-duke`;
   `breastdcedl-full` if you uploaded everything as one Dataset).
3. Set `COHORT`, then **Save Version -> Save & Run All (Commit)**. Run it three times (ispy1, ispy2, duke).
4. When it finishes: **New Dataset** from the output, named **`mnj-cache2-<cohort>`** (Private).
   Measured size per cohort (labeled / all): I-SPY1 1.1 / 1.1 GB, I-SPY2 8.2 / 8.2 GB, Duke 2.1 / 5.2 GB."""),
    params('''COHORT = "ispy1"        # "ispy1", "ispy2" or "duke"
LIMIT = 0                # 0 = every patient (full cohort); 10 only for a quick check
ALL_PATIENTS = False     # True: also the patients without a pCR label (Duke 916 instead of 298)
RAW = ""                 # leave "" to find the BreastDCEDL_<COHORT>_min_crop input automatically
'''),
    code(SETUP),
    code(r'''if not RAW:
    want = f"BreastDCEDL_{COHORT.upper()}_min_crop"
    hits = []
    for root, dirs, files in os.walk("/kaggle/input", followlinks=True):
        if root.count("/") > 7:
            dirs[:] = []; continue
        hits += [os.path.join(root, n) for n in dirs + files if n.startswith(want)]
        dirs[:] = [d for d in dirs if not d.startswith("BreastDCEDL_")]
    assert hits, f"no {want} under /kaggle/input: attach mnj-raw-{COHORT} or set RAW"
    RAW = hits[0] if os.path.isdir(hits[0]) else os.path.dirname(hits[0])
OUT = f"/kaggle/working/cache2_{COHORT}"
cmd = [sys.executable, "scripts/build_cache_v2.py", "--cohort", COHORT, "--raw", RAW, "--out", OUT, "--workers", "4"]
if LIMIT: cmd += ["--limit", str(LIMIT)]
if ALL_PATIENTS: cmd.append("--all-patients")
print(" ".join(cmd)); subprocess.run(cmd, check=True)
'''),
    code(r'''import pandas as pd
idx = pd.read_csv(f"{OUT}/cache_index.csv")
print(json.dumps(json.load(open(f"{OUT}/cache_meta.json")), indent=1))
ok = idx[idx.status == "ok"]
print("tumour-box share clipped by the v1 scaling (per phase):")
display(ok[["sat_pre", "sat_early", "sat_late"]].describe().round(3))
display(idx[idx.status == "error"].head(20))
'''),
]

# --------------------------------------------------------------------------------------------- 03
NB03 = [
    md("""# Step 4: frozen-feature probe: which normalisation x crop x backbone carries pCR signal? (GPU, ~30 min)
Fine-tuning one ViT costs ~30 min and its val AUC is noisy (177 patients, 95% CI about +-0.08). So first,
every input variant goes through **frozen** backbones. Each patient's slice features are averaged and an L2
logistic regression is fitted. Variants are ranked by **5-fold CV AUC on the ~1,100 training patients** (low
variance), and val AUC is shown as a confirmation. The best rows tell step 5 what to fine-tune.

1. Session options: **GPU T4 x2** (backbones are spread over both GPUs), Internet **ON**, secret `GITHUB_TOKEN`
   (or attach the code Dataset).
2. **+ Add Input**: `mnj-cache2-ispy1`, `mnj-cache2-ispy2`, `mnj-cache2-duke` (all three = all labeled patients).
3. First run: `LIMIT = 60` (a few minutes) to check everything works, then `LIMIT = 0`, Save & Run All."""),
    params('''BACKBONES = ["mae", "dinov2_b"]   # also: "vit_sup", "dino_b16", "dinov2_s"
NORMS = ["joint_pct", "joint_wide", "per_phase", "joint_tumor", "pre_ref", "zscore", "sub", "kinetic", "early3"]
CROPS = ["fixed", "tumor"]          # also: "mm"
K = 8                               # slices per patient (central 60% of the tumour)
PREFER = "v2"
LIMIT = 0                           # patients per split; 60 for a quick check
PUSH_RESULTS = False
NOTEBOOK_NAME = "probe"
'''),
    code(SETUP),
    code(r'''import time
OUTD = f"/kaggle/working/probe_{time.strftime('%m%d-%H%M')}"
cmd = [sys.executable, "-m", "src.vitonly.probe", "--backbones", *BACKBONES, "--norms", *NORMS, "--crops", *CROPS,
       "--k", str(K), "--prefer", PREFER, "--out", OUTD, "--cache-root", "/kaggle/input", "/kaggle/working"]
if LIMIT: cmd += ["--limit", str(LIMIT)]
print(" ".join(cmd)); subprocess.run(cmd, check=True)
'''),
    code(r'''import pandas as pd, matplotlib.pyplot as plt
df = pd.read_csv(f"{OUTD}/probe_results.csv")
cols = ["backbone", "norm", "crop", "pool", "cv_auc", "cv_auc_sd", "val_auc", "val_ci_lo", "val_ci_hi", "val_auc_within"]
cols += [c for c in df.columns if c.startswith("val_auc_") and c != "val_auc_within"]
pd.set_option("display.max_rows", 300, "display.width", 220)
display(df[cols].round(3).head(30))
ref = df[df["pool"].isin(["cohort_only", "kinetic_handcrafted"])]
display(ref[cols].round(3))
best = df[df.backbone != "-"].groupby(["norm", "crop"]).cv_auc.max().unstack()
best.plot.barh(figsize=(8, 5), xlim=(0.45, max(0.75, best.max().max() + 0.02)))
plt.axvline(float(ref[ref["pool"] == "cohort_only"].cv_auc.iloc[0]), color="grey", ls="--", label="cohort only")
plt.xlabel("best 5-fold CV AUC on train"); plt.legend(); plt.tight_layout(); plt.show()
top = df[df.backbone != "-"].iloc[0]
print(f"TOP: backbone={top.backbone} norm={top.norm} crop={top.crop} pool={top['pool']} "
      f"cv {top.cv_auc:.3f}, val {top.val_auc:.3f} -> use in step 5")
os.makedirs(f"/kaggle/working/results/{PERSON}/{os.path.basename(OUTD)}", exist_ok=True)
for f in ("probe_results.csv", "probe_val_preds.csv"):
    shutil.copy(f"{OUTD}/{f}", f"/kaggle/working/results/{PERSON}/{os.path.basename(OUTD)}/{f}")
'''),
    code(PUSH),
]

# --------------------------------------------------------------------------------------------- 04
NB04 = [
    md("""# Step 5: fine-tune the improved ViT image-only model (GPU, ~30 min per seed)
Uses the best input from step 4. Changes from B3 (val AUC 0.530), all in `configs/vo_base.yaml`:
- **v2 cache:** the tumour is not clipped (in v1, roughly half of the I-SPY tumour was pure white).
- **Normalisation** (`NORM`) and **tumour-zoom crop**: the tumour fills ~60% of the input instead of ~20-40%.
- **Central tumour slices** instead of every slice down to edge slivers.
- **Patch-token mean pooling** instead of MAE's untrained [CLS] token.
- **LP-FT:** 2 epochs head-only, then the top 4 blocks unfreeze with their own warm-up.
- **Plain BCE** loss, and several seeds averaged (an ensemble), because one val AUC on 177 patients is noisy.

`RUN_CONTROL = True` also runs `vo_b3_repro`, the old B3 recipe through this code. It should land near 0.53,
which shows that any gain comes from the changes rather than the new code.

1. Session options: **GPU T4 x2 or P100**, Internet **ON**, secret `GITHUB_TOKEN` (or the code Dataset);
   attach `mnj-cache2-ispy1`, `mnj-cache2-ispy2`, `mnj-cache2-duke`.
2. First `DEBUG = True` (2 epochs, 48 patients), then the real run: **Save & Run All (Commit)**."""),
    params('''CONFIG = "vo_base"          # vo_base | vo_dinov2 | vo_b3_repro
NORM = "kinetic"            # from step 4's top rows
CROP = "tumor"
BACKBONE = "mae"            # mae | dinov2_b | vit_sup | dino_b16 | dinov2_s
SEEDS = [0, 1, 2]
EXTRA = []                  # more overrides, e.g. ["model.train_blocks=6", "optim.lr_backbone=2.0e-5"]
RUN_CONTROL = False         # also run vo_b3_repro (seed 0)
DEBUG = False
PUSH_RESULTS = False
NOTEBOOK_NAME = "finetune"
'''),
    code(SETUP),
    code(r'''import glob, pandas as pd
def run(config, seed, sets):
    cmd = [sys.executable, "-m", "src.vitonly.finetune", "--config", config, "--seed", str(seed),
           "--cache-root", "/kaggle/input", "/kaggle/working", "--out", "/kaggle/working/runs",
           "--results-dir", f"/kaggle/working/results/{PERSON}", "--set", *sets]
    if DEBUG: cmd.append("--debug")
    print(" ".join(cmd)); subprocess.run(cmd, check=True)
    d = sorted(glob.glob("/kaggle/working/runs/*/"), key=os.path.getmtime)[-1]
    return d, json.load(open(f"{d}/metrics.json"))

sets = [f"data.norm={NORM}", f"data.crop={CROP}", f"model.backbone={BACKBONE}", *EXTRA]
runs = [run(CONFIG, s, sets) for s in SEEDS]
if RUN_CONTROL:
    runs.append(run("vo_b3_repro", 0, ["model.backbone=mae"]))
'''),
    code(r'''from src import stats
rows = [{"run": os.path.basename(d.rstrip("/")), "val_auc": m["val"]["auc"], "ci": m["val"]["auc_ci"],
         "within_cohort": m["val"]["auc_within"], **{f"{c}": v["auc"] for c, v in m["val"]["by_cohort"].items()},
         "best_epoch": m["best_epoch"], "gpu_h": m["gpu_hours"]} for d, m in runs]
display(pd.DataFrame(rows).round(3))
main_runs = [d for d, m in runs[:len(SEEDS)]]
p = pd.concat([pd.read_csv(f"{d}/val_preds.csv").set_index("pid") for d in main_runs], axis=1, keys=range(len(main_runs)))
ens = pd.DataFrame({"label": p[0].label, "cohort": p[0].cohort, "prob": p.xs("prob", axis=1, level=1).mean(1)})
s = stats.summary(ens.label, ens.prob)
by = {c: stats.auc(g.label, g.prob) for c, g in ens.groupby("cohort")}
print(f"ENSEMBLE of {len(main_runs)} seeds: val AUC {s['auc']:.3f} (95% CI {s['auc_ci'][0]:.3f}-{s['auc_ci'][1]:.3f}), "
      f"AUPRC {s['auprc']:.3f} | " + " ".join(f"{c} {v:.3f}" for c, v in by.items()))
print("references (val): old B3 ViT 0.530 | clinical LR B0 0.639 | clinical + size B1 0.653-0.660 | F2 fusion 0.690")
tag = f"vo_{BACKBONE}_{NORM}_{CROP}_ensemble"
os.makedirs(f"/kaggle/working/results/{PERSON}/{tag}", exist_ok=True)
ens.to_csv(f"/kaggle/working/results/{PERSON}/{tag}/val_preds.csv")
json.dump({"runs": [os.path.basename(d.rstrip("/")) for d in main_runs], "val": s, "by_cohort": by},
          open(f"/kaggle/working/results/{PERSON}/{tag}/metrics.json", "w"), indent=2, default=float)
'''),
    code(PUSH.replace("if PUSH_RESULTS:", "if PUSH_RESULTS and not DEBUG:")),
]

# ---------------------------------------------------------------------------------- steps 6-8 (update 2)
HELPERS = r'''# ==== HELPERS (do not edit): training runs, prediction files, comparisons ====
import glob, time
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from src import evaluation as ev, stats
from src.train import find_caches
from src.data.metadata import patient_table
COH = ["ispy1", "ispy2", "duke"]
OUT = f"/kaggle/working/results/{PERSON}/{STEP}"
os.makedirs(OUT, exist_ok=True)
T0 = time.time()
RUNS_JSON = {}
pd.set_option("display.width", 250, "display.max_columns", 40)

def budget_left():
    return TIME_BUDGET_H - (time.time() - T0) / 3600

def say(msg):
    """Timestamped progress line (elapsed and remaining budget), flushed so it shows in the Kaggle log at once."""
    el = (time.time() - T0) / 3600
    print(f"[{time.strftime('%H:%M:%S')} | {el:.2f} h elapsed, {budget_left():.2f} h left] {msg}", flush=True)

def run_cmd(cmd):
    """Run a training subprocess and stream its output line by line into this notebook (subprocess.run alone
    shows nothing until it ends, and the child's stdout is block-buffered without PYTHONUNBUFFERED)."""
    print("\n" + " ".join(cmd), flush=True)
    t = time.time()
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
                         env={**os.environ, "PYTHONUNBUFFERED": "1"})
    for line in p.stdout:
        print(line, end="", flush=True)
    if p.wait():
        raise subprocess.CalledProcessError(p.returncode, cmd)
    say(f"finished in {(time.time() - t) / 60:.1f} min")

def check_caches(version):
    caches = find_caches(["/kaggle/input", "/kaggle/working"])
    info = {c: json.load(open(f"{d}/cache_meta.json")).get("builder_version", 1) for c, d in caches.items()}
    print("caches:", {c: f"builder v{v}: {caches[c]}" for c, v in info.items()})
    if version is not None:
        bad = {c: v for c, v in info.items() if v != version}
        assert not bad and len(info) == 3, (f"need cache builder v{version} for all 3 cohorts (attach mnj-cache-v2); "
                                            f"found {info}")
    return caches

def _copy(d, label):
    os.makedirs(f"{OUT}/{label}", exist_ok=True)
    for f in ("val_preds.csv", "metrics.json", "log.csv", "config_resolved.yaml", "export_preds.csv",
              "train_preds.csv", "encoder.json"):
        if os.path.exists(f"{d}/{f}"):
            shutil.copy(f"{d}/{f}", f"{OUT}/{label}/{f}")

def train(config, seed, sets=(), label=None, cohorts=None):
    """One src.train run (B3 / F2 ...) -> (run_dir, metrics). Its small files are copied to OUT/<label>/."""
    cmd = [sys.executable, "-m", "src.train", "--config", config, "--seed", str(seed), "--out", "/kaggle/working/runs"]
    if CACHE_VERSION is not None: cmd += ["--cache-version", str(CACHE_VERSION)]
    if cohorts: cmd += ["--cohorts", *cohorts]
    if DEBUG: cmd.append("--debug")
    if sets: cmd += ["--set", *sets]
    run_cmd(cmd)
    d = max(glob.glob("/kaggle/working/runs/*/"), key=os.path.getmtime).rstrip("/")
    if label: _copy(d, label)
    return d, json.load(open(f"{d}/metrics.json"))

def finetune(config, seed, sets=(), label=None, cohorts=None):
    """One src.vitonly.finetune run (our pipeline: ViT-only vo_base / fusion vo_fusion) -> run_dir."""
    cmd = [sys.executable, "-m", "src.vitonly.finetune", "--config", config, "--seed", str(seed),
           "--cache-root", "/kaggle/input", "/kaggle/working", "--out", "/kaggle/working/runs"]
    if cohorts: cmd += ["--cohorts", *cohorts]
    if DEBUG: cmd.append("--debug")
    if sets: cmd += ["--set", *sets]
    run_cmd(cmd)
    d = max(glob.glob("/kaggle/working/runs/*/"), key=os.path.getmtime).rstrip("/")
    if label: _copy(d, label)
    return d

def note_runs(key, dirs):
    """label -> run folder names, in OUT/runs.json: step 8 uses it to find the checkpoints."""
    RUNS_JSON[key] = [os.path.basename(d) for d in dirs]
    json.dump(RUNS_JSON, open(f"{OUT}/runs.json", "w"), indent=1)

def preds_of(dirs):
    fr = [ev.load_preds(f"{d}/val_preds.csv") for d in dirs]
    return fr[0] if len(fr) == 1 else ev.ensemble(fr)

def save_preds(label, df):
    os.makedirs(f"{OUT}/{label}", exist_ok=True)
    df.to_csv(f"{OUT}/{label}/val_preds.csv", index=False)
    return df

def repo_preds(pattern):
    hits = sorted(glob.glob(f"results/*/{pattern}/val_preds.csv"))
    return preds_of([os.path.dirname(h) for h in hits]) if hits else None

def train_auc(d):
    """AUC on the training patients from export_preds.csv (B3 exports after training): the overfitting gap."""
    f = f"{d}/export_preds.csv"
    if not os.path.exists(f): return np.nan
    e = pd.read_csv(f); e = e[e.split == "train"]
    return stats.auc(e.label, e.prob)

def vo_train_auc(d):
    """Training-set AUC of a src.vitonly run (metrics.json): the overfitting gap."""
    return json.load(open(f"{d}/metrics.json"))["val"].get("train_auc", np.nan)

def compare(preds, ref):
    """One row per model on the patients all models share: AUC (DeLong CI), AUPRC, Brier, ECE, the 90%-spec
    operating point (threshold chosen on these same val patients: optimistic), and the paired DeLong test
    and paired bootstrap of the AUC difference vs `ref`."""
    preds = ev.align({k: v for k, v in preds.items() if v is not None})
    rows = []
    for k, d in preds.items():
        r = {"model": k, **ev.summary_row(d.label, d.prob)}
        if k != ref and ref in preds:
            y = preds[ref].label
            dl = ev.delong(y, preds[ref].prob, d.prob)
            pb = stats.paired_bootstrap_auc_diff(y, preds[ref].prob, d.prob)
            r.update(diff_vs_ref=dl["diff"], delong_ci_lo=dl["ci"][0], delong_ci_hi=dl["ci"][1], delong_p=dl["p"],
                     boot_p=pb["p"])
        rows.append(r)
    cols = ["model", "n", "pcr", "auc", "ci_lo", "ci_hi", "auprc", "brier", "ece", "sens@90spec", "ppv@90spec",
            "npv@90spec", "diff_vs_ref", "delong_ci_lo", "delong_ci_hi", "delong_p", "boot_p"]
    t = pd.DataFrame(rows)
    return t[[c for c in cols if c in t]]

def subtype_wide(preds, by="subtype"):
    """AUC (95% CI) per subtype (or cohort) for every model, all on the same patients; n / pCR+ per group."""
    preds = ev.align({k: v for k, v in preds.items() if v is not None})
    tabs = {k: ev.subgroup_table(d, by).set_index(by) for k, d in preds.items()}
    first = next(iter(tabs.values()))
    out = pd.DataFrame({"n": first.n.astype(int), "pCR+": first.pcr.astype(int)})
    for k, t in tabs.items():
        out[k] = [f"{a:.3f} ({lo:.2f}-{hi:.2f})" if a == a else "n/a (one class)"
                  for a, lo, hi in zip(t.auc, t.ci_lo, t.ci_hi)]
    return out

B1_VAL = repo_preds("b1_lr_s0_*")                       # clinical + tumour size, logistic regression (val 0.653)
B0_VAL = repo_preds("b0_lr_s0_*")                       # clinical only (val 0.639)
AKULA_B3_V2 = repo_preds("b3_vit_s0_1019-0302_*")       # Akula's B3 on cache v2 (val 0.559)
B3_V1 = repo_preds("b3_vit_s0_1009-1616_*")             # B3 on the old cache (val 0.530)
F2_V1 = repo_preds("f2_attn_s0_1009-1605_*")            # fusion on the old cache (val 0.690)
print("reference predictions from the repo:", {k: v is not None for k, v in
      dict(B1=B1_VAL, B0=B0_VAL, B3_v2_Akula=AKULA_B3_V2, B3_v1=B3_V1, F2_v1=F2_V1).items()})
'''

ATTACH = """Kaggle setup: Accelerator **GPU T4 x2** (one GPU is used), Internet **ON**. **+ Add Input**:
- **`mnj-cache-v2`** (Akula's builder-v2 cache, all 3 cohorts). With `CACHE_VERSION = 2` the run stops if
  another cache is picked.
- the code: the `mnj-code-vaib` Dataset (upload the new zip as a **new version** first) or the `GITHUB_TOKEN` secret.

Use **Save Version -> Save & Run All (Commit)**: these runs take hours and continue with the browser closed.
Results go to the Output tab under `results/<PERSON>/<step>/`. Keep this notebook's output: step 8 reads it."""

NB06 = [
    md("""# Step 6: reproduce Akula's cache-v2 result, then our ViT-only model on cache v2 (GPU, ~3 h)
Akula's update: B3 (ViT image-only, `b3_vit`, seed 0) on cache v2 gave **val AUC 0.559** (old cache: 0.530).
1. **B3 reproduction:** the same procedure (`b3_vit`, seed 0, cache v2, no overrides) and a paired
   comparison with his committed predictions. GPU training is not bit-exact; an AUC within ~0.03 and highly
   correlated predictions count as a match.
2. **Probe on cache v2:** our step-4 sweep again. The first probe used the old clipped cache; v2 has a
   tumour-based clip ceiling and a fixed mm scale.
3. **Our ViT-only model on cache v2:** the probe's top setting, 3 seeds, ensemble, then paired DeLong and
   bootstrap tests against B3.

""" + ATTACH),
    params('''STEP = "step6"
CACHE_VERSION = 2          # Akula's mnj-cache-v2
RUN_B3 = True              # 1. reproduce Akula's B3 (~0.5 h)
RUN_PROBE = True           # 2. probe on cache v2 (~0.5 h)
PROBE_BACKBONES = ["mae", "dinov2_b"]
PROBE_NORMS = ["joint_pct", "per_phase", "joint_tumor", "pre_ref", "zscore", "sub", "kinetic", "early3"]
PROBE_CROPS = ["fixed", "tumor"]
RUN_VITONLY = True         # 3. fine-tune the probe's top setting (~0.5 h per seed)
VITONLY_SEEDS = [0, 1, 2]
VITONLY_EXTRA = []         # extra overrides, e.g. ["model.train_blocks=2"]
TIME_BUDGET_H = 11.0
DEBUG = False              # True: 2 epochs on 48 patients per run (a few minutes) to check the notebook
PUSH_RESULTS = False
NOTEBOOK_NAME = "step6"
'''),
    code(SETUP),
    code(HELPERS),
    code('''caches = check_caches(CACHE_VERSION)'''),
    md("## 1. B3 reproduction (Akula's procedure)"),
    code(r'''preds = {"B3, old cache v1 (repo)": B3_V1, "B3, cache v2 (Akula, repo)": AKULA_B3_V2}
if RUN_B3:
    d, m = train("b3_vit", 0, [], label="step6_b3_repro")
    note_runs("b3_repro", [d])
    preds["B3, cache v2 (reproduced)"] = ev.load_preds(f"{d}/val_preds.csv")
    a, b = ev.align({"a": AKULA_B3_V2, "b": preds["B3, cache v2 (reproduced)"]}).values()
    print(f"\nAkula val AUC {stats.auc(a.label, a.prob):.3f} | reproduced {stats.auc(b.label, b.prob):.3f} | "
          f"correlation of the two runs' predictions r = {np.corrcoef(a.prob, b.prob)[0, 1]:.2f} | "
          f"train AUC (overfitting) {train_auc(d):.3f} (Akula: 0.873)")
display(compare(preds, "B3, cache v2 (Akula, repo)").round(3))
'''),
    md("## 2. Probe on cache v2 (frozen backbones, CV AUC on train)"),
    code(r'''if RUN_PROBE:
    pdir = "/kaggle/working/probe_v2"
    cmd = [sys.executable, "-m", "src.vitonly.probe", "--backbones", *PROBE_BACKBONES, "--norms", *PROBE_NORMS,
           "--crops", *PROBE_CROPS, "--prefer", "uint8", "--out", pdir, "--cache-root", "/kaggle/input", "/kaggle/working"]
    if DEBUG: cmd += ["--limit", "40"]
    print(" ".join(cmd)); subprocess.run(cmd, check=True)
    probe = pd.read_csv(f"{pdir}/probe_results.csv")
    os.makedirs(f"{OUT}/step6_probe", exist_ok=True); probe.to_csv(f"{OUT}/step6_probe/probe_results.csv", index=False)
    display(probe.head(15).round(3))
    top = probe[probe.backbone != "-"].iloc[0]
    TOP = dict(backbone=top.backbone, norm=top.norm, crop=top.crop, pool=top["pool"])
else:
    TOP = dict(backbone="dinov2_b", norm="sub", crop="tumor", pool="gap")     # step-4 winner on the old cache
print("TOP setting for fine-tuning:", TOP)
'''),
    md("## 3. Our ViT-only model on cache v2 (3 seeds + ensemble) vs B3"),
    code(r'''if RUN_VITONLY:
    cfg = "vo_dinov2" if TOP["backbone"].startswith("dinov2") else "vo_base"
    sets = [f"data.norm={TOP['norm']}", f"data.crop={TOP['crop']}", f"model.backbone={TOP['backbone']}",
            f"model.pool={TOP['pool']}", "data.prefer_cache=uint8", *VITONLY_EXTRA]
    dirs = []
    for s in VITONLY_SEEDS:
        if budget_left() < 0.7:
            print(f"seed {s} skipped: time budget"); continue
        dirs.append(finetune(cfg, s, sets, f"step6_vitonly_s{s}"))
    note_runs("vitonly", dirs)
    preds["ViT-only vaib, cache v2 (ensemble)"] = save_preds("step6_vitonly_ensemble", preds_of(dirs))
    for d in dirs:
        print(os.path.basename(d), "val AUC", round(json.load(open(f"{d}/metrics.json"))["val"]["auc"], 3))
tab = compare(preds, "B3, cache v2 (Akula, repo)")
tab.to_csv(f"{OUT}/step6_summary.csv", index=False)
display(tab.round(3))
print("diff_vs_ref > 0 with delong_p < 0.05 = significantly better than Akula's B3 on the same 177 patients")
'''),
    code(PUSH),
]

NB07 = [
    md("""# Step 7: regularisation sweep for the ViT (point 1) + ViT-clinical fusion on cache v2 (point 2) (GPU, ~5-6 h)
**Point 1, regularisation.** B3 on cache v2 overfits (train AUC 0.87 vs val 0.56). Each run below changes
**one** thing against `base`, which is Akula's sweep list from `kaggle/11_sweep.ipynb`: frozen ViT (linear
probe), 2 trainable blocks, skipping near-empty slices, stronger augmentation, dropout 0.5 + weight decay, and
the supervised ImageNet backbone. The table shows val AUC, **train AUC (the overfitting gap)**, and the paired
DeLong / bootstrap difference vs `base`.

**Point 2, fusion.** F2 (`f2_attn`: ViT slice tokens + clinical tokens through attention) on cache v2, 3 seeds
+ ensemble. AUC overall, per cohort and **within subtypes** (HR+/HER2-, HER2+, triple-negative), compared
with B1 (clinical + tumour size) and B3 by paired DeLong. `FUSION_USE_BEST_SWEEP = True` also applies the
best sweep setting to F2. That choice is made on val, so mark it as such in the report.

""" + ATTACH),
    params('''STEP = "step7"
CACHE_VERSION = 2
RUN_SWEEP = False                 # Akula already ran this sweep (results/A/sweep_b3_vit_1019-0406: best blocks_2
                                  # 0.579 vs base 0.559, nothing significant). True = rerun it here (~3.5 h)
SWEEP_SEEDS = [0]                 # [0, 1, 2] to confirm a winner (3x the time)
RUNS = {                          # name: overrides of b3_vit; the FIRST entry is the baseline (Akula's list)
    "base":         ["optim.patience=15"],
    "frozen":       ["optim.patience=15", "model.train_blocks=0"],
    "blocks_2":     ["optim.patience=15", "model.train_blocks=2"],
    "min_area_0.1": ["optim.patience=15", "data.min_area_frac=0.1"],
    "strong_aug":   ["optim.patience=15", "aug.rotate_deg=30", "aug.intensity=0.2", "aug.scale=[0.8, 1.2]"],
    "dropout_0.5":  ["optim.patience=15", "model.dropout=0.5", "optim.weight_decay=0.1"],
    "supervised":   ["optim.patience=15", "model.backbone=google/vit-base-patch16-224"],
}
RUN_FUSION = True
FUSION_CONFIG = "f2_attn"         # F2 (main model); "f1_concat" = concatenation baseline
FUSION_SEEDS = [0, 1, 2]
FUSION_EXTRA = []                 # overrides for F2, e.g. ["model.train_blocks=2"] (Akula's best sweep setting)
FUSION_USE_BEST_SWEEP = False     # True: add the best sweep entry's overrides to F2 (chosen on val)
TIME_BUDGET_H = 11.0
DEBUG = False
PUSH_RESULTS = False
NOTEBOOK_NAME = "step7"
'''),
    code(SETUP),
    code(HELPERS),
    code('''caches = check_caches(CACHE_VERSION)'''),
    md("## Point 1: regularisation sweep (B3 on cache v2)"),
    code(r'''sweep = {}
if RUN_SWEEP:
    for name, sets in RUNS.items():
        for s in SWEEP_SEEDS:
            if budget_left() < 0.8:
                print(f"{name} seed {s} skipped: time budget"); continue
            d, m = train("b3_vit", s, sets, label=f"step7_sweep_{name}_s{s}")
            sweep.setdefault(name, []).append(d)
            print(f"{name} s{s}: val AUC {m['val']['auc']:.3f}, train AUC {train_auc(d):.3f}, best epoch {m['best_epoch']}")
    note_runs("sweep", [d for ds in sweep.values() for d in ds])
    sp = {n: preds_of(ds) for n, ds in sweep.items()}
    tab = compare(sp, "base")
    tab.insert(1, "overrides", [" ".join(RUNS[n]) for n in tab.model])
    tab.insert(2, "train_auc", [np.nanmean([train_auc(d) for d in sweep[n]]) for n in tab.model])
    tab.insert(3, "gap", tab.train_auc - tab.auc)
    tab.to_csv(f"{OUT}/step7_sweep_summary.csv", index=False)
    display(tab.round(3))
    best = tab.sort_values("auc", ascending=False).model.iloc[0]
    note_runs("sweep_best", sweep[best])
    save_preds("step7_sweep_best", sp[best])
    print(f"best on val: {best} (overrides {RUNS[best]}). Trust it only if delong_p < 0.05 vs base; "
          "confirm with SWEEP_SEEDS = [0, 1, 2].")
'''),
    md("## Point 2: ViT + clinical fusion (F2) on cache v2, overall / per cohort / within subtypes"),
    code(r'''if RUN_FUSION:
    extra = list(FUSION_EXTRA)
    if FUSION_USE_BEST_SWEEP and sweep:
        extra += [s for s in RUNS[best] if s not in extra]
    dirs = []
    for s in FUSION_SEEDS:
        if budget_left() < 0.8:
            print(f"fusion seed {s} skipped: time budget"); continue
        d, m = train(FUSION_CONFIG, s, extra, label=f"step7_fusion_s{s}")
        dirs.append(d)
        print(f"{FUSION_CONFIG} s{s}: val AUC {m['val']['auc']:.3f}")
    note_runs("fusion", dirs)
    f2 = save_preds("step7_fusion_ensemble", preds_of(dirs))
    b3 = preds_of(sweep["base"]) if sweep.get("base") else AKULA_B3_V2
    models = {"B1 clinical + size (LR)": B1_VAL, "B0 clinical (LR)": B0_VAL, "B3 ViT image-only, v2": b3,
              "F2 fusion, old cache v1": F2_V1, f"F2 fusion, cache v2 ({len(dirs)} seeds)": f2}
    tab = compare(models, "B1 clinical + size (LR)")
    tab.to_csv(f"{OUT}/step7_fusion_summary.csv", index=False)
    display(tab.round(3))
    print("\nAUC within subtypes [95% CI] n=patients/pCR+:")
    st = subtype_wide(models); st.to_csv(f"{OUT}/step7_fusion_by_subtype.csv"); display(st)
    print("\nAUC per cohort:")
    sc = subtype_wide(models, "cohort"); sc.to_csv(f"{OUT}/step7_fusion_by_cohort.csv"); display(sc)
'''),
    code(PUSH),
]

NB08 = [
    md("""# Step 8: statistics (point 3), leave-one-cohort-out (point 4), final test (point 4, OFF by default)
**Point 3, statistics** on the validation predictions of every model: AUC with DeLong 95% CI, AUPRC, Brier,
ECE, sensitivity / PPV / NPV at 90% specificity, the paired DeLong test vs the clinical baseline B1,
calibration (reliability) plots, and AUC within subtypes and cohorts. It reads the repo's committed results plus
any attached step-6 / step-7 notebook outputs (CPU part, minutes).

**Point 4a, leave-one-cohort-out (LOCO):** for each cohort, train on the other two (early stopping on their
val), then score the held-out cohort's train + val patients, which the model never saw. The clinical B1 is run
the same way for comparison (GPU, ~0.5 h per model per cohort).

**Point 4b, the final test evaluation:** **once**, on the frozen final models, with thresholds taken from val.
`FINAL_TEST = False` by default. Agree with the team before running it (plan D-006: the test set is used once;
every use is logged in `final_eval_log.csv`). It needs the step-6/7 outputs attached (their checkpoints).

Kaggle setup: GPU T4 x2 (for LOCO), Internet ON. **+ Add Input**: `mnj-cache-v2`, the code (`mnj-code-vaib`
new version or the `GITHUB_TOKEN` secret), and the **outputs of your step-6 and step-7 notebooks**
(+ Add Input -> Your Work -> Notebooks)."""),
    params('''STEP = "step8"
CACHE_VERSION = 2
RUN_STATS = True
REFERENCE = "B1 clinical + size (LR)"
MODELS = {   # name: run-folder name pattern (glob) under results/ of the repo or the attached outputs; seeds averaged
    "B1 clinical + size (LR)":            "b1_lr_s0_*",
    "B0 clinical (LR)":                   "b0_lr_s0_*",
    "B3 ViT, old cache v1":               "b3_vit_s0_1009-1616_*",
    "B3 ViT, cache v2 (Akula)":           "b3_vit_s0_1019-0302_*",
    "B3 ViT, cache v2, 2 blocks (Akula sweep)": "b3_vit_s0_1019-0500_*",
    "B3 ViT, cache v2, best regularised (step 7)": "step7_sweep_best",
    "ViT-only vaib, old cache (ens.)":    "vo_mae_kinetic_tumor_ensemble",
    "ViT-only vaib, cache v2 (ens.)":     "step6_vitonly_ensemble",
    "F2 fusion, old cache v1":            "f2_attn_s0_1009-1605_*",
    "F2 fusion, cache v2 (ens.)":         "step7_fusion_ensemble",
}
RUN_LOCO = True
LOCO_CONFIGS = ["f2_attn", "b3_vit"]     # models retrained per held-out cohort
LOCO_SEED = 0
LOCO_EXTRA = []                          # e.g. the best sweep overrides from step 7
FINAL_TEST = False                       # True ONCE, with the team's agreement
FINAL_CONFIRM = ""                       # must be "I use the test set once" when FINAL_TEST = True
FINAL_MODELS = {   # name: "step:key" of runs.json written by step 6 / 7 (checkpoints from the attached outputs)
    "F2 fusion, cache v2": "step7:fusion",
    "B3 ViT, cache v2, best regularised": "step7:sweep_best",
    "ViT-only vaib, cache v2": "step6:vitonly",
}
TIME_BUDGET_H = 11.0
DEBUG = False
PUSH_RESULTS = False
NOTEBOOK_NAME = "step8"
'''),
    code(SETUP),
    code(HELPERS),
    md("## Point 3: statistics on validation"),
    code(r'''ROOTS = ["results", "/kaggle/input"]
def collect(pattern):
    seen, hits = set(), []
    for r in ROOTS:
        for h in sorted(glob.glob(f"{r}/**/{pattern}/val_preds.csv", recursive=True)):
            name = os.path.basename(os.path.dirname(h))
            if name not in seen:            # the same run can sit in the repo and in an attached output
                seen.add(name); hits.append(h)
    return hits

if RUN_STATS:
    say(f"POINT 3: collecting val predictions of {len(MODELS)} models from {ROOTS}")
    preds = {}
    for i, (name, pat) in enumerate(MODELS.items(), 1):
        hits = collect(pat)
        if not hits:
            print(f"  [{i}/{len(MODELS)}] missing (not run / not attached): {name} [{pat}]", flush=True); continue
        preds[name] = preds_of([os.path.dirname(h) for h in hits])
        print(f"  [{i}/{len(MODELS)}] {name}: {len(hits)} run(s), {len(preds[name])} val patients", flush=True)
    say(f"computing AUC / DeLong / bootstrap / 90%-spec operating points for {len(preds)} models ...")
    tab = compare(preds, REFERENCE)
    say("statistics done")
    tab.to_csv(f"{OUT}/step8_val_statistics.csv", index=False)
    display(tab.round(3))
    print("sens/ppv/npv@90spec: threshold chosen on these val patients (optimistic); the final test uses val thresholds.")
    say("calibration plots ...")
    al = ev.align(preds)
    fig, ax = plt.subplots(1, 2, figsize=(13, 5))
    ev.plot_reliability(ax[0], {k: (v.label, v.prob) for k, v in al.items() if "B1" in k or "F2" in k or "B0" in k})
    ev.plot_reliability(ax[1], {k: (v.label, v.prob) for k, v in al.items() if "ViT" in k or "B3" in k},
                        "Calibration, image-only models (val)")
    plt.tight_layout(); plt.savefig(f"{OUT}/step8_calibration.png", dpi=110); plt.show()
    say("AUC within subtypes and cohorts ...")
    st = subtype_wide(preds); st.to_csv(f"{OUT}/step8_val_by_subtype.csv"); print("AUC within subtypes:"); display(st)
    sc = subtype_wide(preds, "cohort"); sc.to_csv(f"{OUT}/step8_val_by_cohort.csv"); print("AUC per cohort:"); display(sc)
    say(f"POINT 3 done -> {OUT}")
'''),
    md("## Point 4a: leave-one-cohort-out"),
    code(r'''if RUN_LOCO:
    caches = check_caches(CACHE_VERSION)
    from src.predict_run import score_run
    rows = []
    for held in COH:
        others = [c for c in COH if c != held]
        tr = patient_table("train", others, cache_dirs=caches)                 # same patients as the image models
        sc_t = patient_table(["train", "val"], [held], cache_dirs=caches)
        b1 = ev.clinical_preds(tr, sc_t, "b1_lr")
        r = ev.delong_ci(b1.label, b1.prob)
        rows.append({"model": "B1 clinical + size (LR)", "held_out": held, "n": len(b1), "pcr": int(b1.label.sum()),
                     "auc": r["auc"], "ci_lo": r["ci"][0], "ci_hi": r["ci"][1]})
        for cfg in LOCO_CONFIGS:
            if budget_left() < 0.7:
                print(f"{cfg} / {held} skipped: time budget"); continue
            d, m = train(cfg, LOCO_SEED, ["export.after_train=false", *LOCO_EXTRA],
                         label=f"step8_loco_{cfg}_{held}", cohorts=others)
            p = score_run(d, [held], ["train", "val"])
            p.to_csv(f"{OUT}/step8_loco_{cfg}_{held}/heldout_preds.csv", index=False)
            r = ev.delong_ci(p.label, p.prob)
            rows.append({"model": cfg, "held_out": held, "n": len(p), "pcr": int(p.label.sum()), "auc": r["auc"],
                         "ci_lo": r["ci"][0], "ci_hi": r["ci"][1], "val_auc_training_cohorts": m["val"]["auc"]})
            print(f"{cfg} trained on {others} -> {held}: AUC {r['auc']:.3f} ({r['ci'][0]:.2f}-{r['ci'][1]:.2f})")
    loco = pd.DataFrame(rows)
    loco.to_csv(f"{OUT}/step8_loco.csv", index=False)
    display(loco.round(3))
    display(loco.pivot(index="model", columns="held_out", values="auc").round(3))
'''),
    md("## Point 4b: final test evaluation (once)"),
    code(r'''if FINAL_TEST:
    assert FINAL_CONFIRM == "I use the test set once", 'set FINAL_CONFIRM = "I use the test set once"'
    from src.predict_run import score_run
    say("POINT 4b: FINAL TEST, looking for runs.json and checkpoints ...")
    rj = {}
    for f in glob.glob("/kaggle/input/**/runs.json", recursive=True) + glob.glob("/kaggle/working/results/**/runs.json", recursive=True):
        step = os.path.basename(os.path.dirname(f))
        rj.setdefault(step, {}).update(json.load(open(f)))
    all_runs = {d.name: d for d in ev.find_run_dirs(["/kaggle/input", "/kaggle/working"])}
    train_t, val_t = patient_table("train", COH), patient_table("val", COH)
    test_t = patient_table("test", COH, allow_test=True)
    final, log = {}, []
    b1_val = ev.clinical_preds(train_t, val_t, "b1_lr")
    final["B1 clinical + size (LR)"] = (ev.clinical_preds(train_t, test_t, "b1_lr"),
                                        ev.threshold_at_spec(b1_val.label, b1_val.prob))
    say(f"B1 done; test set {len(test_t)} patients. Scoring {len(FINAL_MODELS)} models ...")
    for name, key in FINAL_MODELS.items():
        step, k = key.split(":")
        ids = rj.get(step, {}).get(k, [])
        dirs = [all_runs[i] for i in ids if i in all_runs]
        say(f"{name}: {len(dirs)} checkpoint(s) found for {key}")
        if not dirs:
            print(f"SKIPPED {name}: no checkpoints for {key} (attach the {step} notebook output; "
                  "a model reused from the repo has predictions but no checkpoint)"); continue
        tests = [score_run(d, COH, ["test"], final=True) for d in dirs]
        log += [{"time": time.strftime("%Y-%m-%d %H:%M:%S"), "model": name, "run": d.name, "n": len(t)} for d, t in zip(dirs, tests)]
        vals = preds_of(dirs)
        final[name] = (ev.ensemble(tests) if len(tests) > 1 else tests[0], ev.threshold_at_spec(vals.label, vals.prob))
    fdir = f"/kaggle/working/results/{PERSON}/final_test"; os.makedirs(fdir, exist_ok=True)
    pd.DataFrame(log).to_csv(f"{fdir}/final_eval_log.csv", mode="a", index=False,
                             header=not os.path.exists(f"{fdir}/final_eval_log.csv"))
    aligned = ev.align({k: v[0] for k, v in final.items()})       # the test patients every model scored
    ref = aligned["B1 clinical + size (LR)"]
    rows = []
    for name, (_, t) in final.items():
        p = aligned[name]
        r = {"model": name, **ev.summary_row(p.label, p.prob, t=t)}
        if name != "B1 clinical + size (LR)":
            dl = ev.delong(ref.label, ref.prob, p.prob)
            r.update(diff_vs_B1=dl["diff"], delong_ci_lo=dl["ci"][0], delong_ci_hi=dl["ci"][1], delong_p=dl["p"])
        rows.append(r)
        p.to_csv(f"{fdir}/{name.replace(' ', '_').replace(',', '')}_test_preds.csv", index=False)
    ft = pd.DataFrame(rows); ft.to_csv(f"{fdir}/final_test_statistics.csv", index=False)
    say(f"POINT 4b done -> {fdir}")
    print(f"TEST SET: {len(ref)} patients, {int(ref.label.sum())} pCR. Thresholds from val (90% spec)."); display(ft.round(3))
    fp = aligned
    st = subtype_wide(fp); st.to_csv(f"{fdir}/final_test_by_subtype.csv"); display(st)
    sc = subtype_wide(fp, "cohort"); sc.to_csv(f"{fdir}/final_test_by_cohort.csv"); display(sc)
    fig, ax = plt.subplots(figsize=(6.5, 5)); ev.plot_reliability(ax, {k: (v.label, v.prob) for k, v in fp.items()}, "Calibration (test)")
    plt.tight_layout(); plt.savefig(f"{fdir}/final_test_calibration.png", dpi=110); plt.show()
else:
    print("final test not run (FINAL_TEST = False)")
'''),
    code(PUSH),
]


LOCO_OURS = r'''if RUN_LOCO:
    import re
    caches = check_caches(CACHE_VERSION)
    from src.predict_run import score_run
    bs = {}
    if LOCO_SETS is None:
        found = sorted(glob.glob("/kaggle/input/**/best_setting.json", recursive=True))
        bs = json.load(open(found[0])) if found else {}
        sets = bs.get("overrides", ["model.backbone=dinov2_b", "optim.lr_backbone=1.0e-5", "data.norm=sub",
                                    "data.crop=tumor", "model.pool=gap"])
        print("LOCO setting:", bs.get("name", "default: dinov2_b + sub + tumour crop (attach the step-7 output)"), sets)
    else:
        sets = list(LOCO_SETS)
    fsets = bs.get("fusion_overrides", sets)
    rows = []
    n_jobs, job = len(COH) * len(LOCO_MODELS), 0
    say(f"POINT 4a: LOCO, {n_jobs} trainings ({', '.join(LOCO_MODELS)}) x held-out {COH}")
    for held in COH:
        others = [c for c in COH if c != held]
        say(f"=== held-out cohort {held.upper()} (train on {others}) ===")
        tr = patient_table("train", others, cache_dirs=caches)               # same patients as the image models
        sc_t = patient_table(["train", "val"], [held], cache_dirs=caches)
        b1 = ev.clinical_preds(tr, sc_t, "b1_lr")
        r = ev.delong_ci(b1.label, b1.prob)
        rows.append({"model": "B1 clinical + size (LR)", "held_out": held, "n": len(b1), "pcr": int(b1.label.sum()),
                     "auc": r["auc"], "ci_lo": r["ci"][0], "ci_hi": r["ci"][1]})
        say(f"B1 clinical + size -> {held}: AUC {r['auc']:.3f} ({len(b1)} patients, {int(b1.label.sum())} pCR)")
        for name, cfg in LOCO_MODELS.items():
            job += 1
            if budget_left() < 0.9:
                say(f"[{job}/{n_jobs}] {name} / {held} skipped: time budget"); continue
            label = "step8_loco_" + re.sub(r"[^a-z0-9]+", "_", name.lower()) + f"_{held}"
            say(f"[{job}/{n_jobs}] training {name} ({cfg}) on {others} ({len(tr)} train patients) ...")
            d = finetune(cfg, LOCO_SEED, fsets if cfg == "vo_fusion" else sets, label, cohorts=others)
            m = json.load(open(f"{d}/metrics.json"))
            say(f"[{job}/{n_jobs}] {name}: val AUC on {others} {m['val']['auc']:.3f}; scoring held-out {held} ...")
            p = score_run(d, [held], ["train", "val"])
            p.to_csv(f"{OUT}/{label}/heldout_preds.csv", index=False)
            r = ev.delong_ci(p.label, p.prob)
            rows.append({"model": name, "held_out": held, "n": len(p), "pcr": int(p.label.sum()), "auc": r["auc"],
                         "ci_lo": r["ci"][0], "ci_hi": r["ci"][1], "val_auc_training_cohorts": m["val"]["auc"]})
            print(f"{name} trained on {others} -> {held}: AUC {r['auc']:.3f} ({r['ci'][0]:.2f}-{r['ci'][1]:.2f})")
        pd.DataFrame(rows).to_csv(f"{OUT}/step8_loco.csv", index=False)     # partial table after each cohort
    loco = pd.DataFrame(rows)
    loco.to_csv(f"{OUT}/step8_loco.csv", index=False)
    say(f"POINT 4a done -> {OUT}/step8_loco.csv")
    display(loco.round(3))
    display(loco.pivot(index="model", columns="held_out", values="auc").round(3))
'''

ATTACH_OURS = """Kaggle setup: Accelerator **GPU T4 x2** (one GPU is used), Internet **ON**. **+ Add Input**:
- the caches: `mnj-cache-ispy1`, `mnj-cache-ispy2`, `mnj-cache-duke`. Our pipeline normalises the images
  itself (`data.norm`), so any attached cache works; `mnj-cache2-*` (raw) or `mnj-cache-v2` are used
  automatically if attached;
- the code: the `mnj-code-vaib` Dataset (upload the new zip as a **new version** first) or the `GITHUB_TOKEN` secret.

Use **Save Version -> Save & Run All (Commit)**: these runs take hours and continue with the browser closed.
Results go to the Output tab under `results/<PERSON>/<step>/`. Keep this notebook's output: step 8 reads it."""

NB07 = [
    md("""# Step 7: best normalisation, regularisation (point 1), fusion with clinical data (point 2) (GPU, ~6-8 h)
Everything uses **our pipeline** (`src/vitonly`): our normalisation, tumour crop and backbone. Akula's cache v2
uses one fixed normalisation; we compare against it later.
- **A. Best normalisation:** the two strongest ViT-only settings so far, 3 seeds each, ensemble, paired DeLong.
  The "(step 5)" one is reused from the repo (val 0.574) with `REUSE_STEP5`. The best on val is carried
  forward (`best_setting.json`); that choice is made on val, so say so in the report.
- **B. Regularisation (point 1)** of the best setting: frozen ViT (linear probe), 2 trainable blocks,
  largest-tumour-area slices, stronger augmentation, dropout 0.5 + weight decay. Each run changes one thing
  vs `base`, and train AUC is reported to show the overfitting gap.
- **C. Fusion (point 2):** the best setting + clinical tokens (HR, HER2, race, menopause, age, tumour-box
  volume) through attention (the F2 design, `configs/vo_fusion.yaml`), 3 seeds. AUC overall, per cohort and
  **within subtypes**, paired DeLong vs B1 (clinical + size).

""" + ATTACH_OURS),
    params('''STEP = "step7"
CACHE_VERSION = None              # our pipeline: no cache-version requirement
CANDIDATES = {                    # ViT-only settings (overrides of configs/vo_base.yaml)
    "dinov2_b + sub + tumour crop (probe #1)": ["model.backbone=dinov2_b", "optim.lr_backbone=1.0e-5",
                                               "data.norm=sub", "data.crop=tumor", "model.pool=gap"],
    "mae + kinetic + tumour crop (step 5)":    ["model.backbone=mae", "data.norm=kinetic", "data.crop=tumor",
                                               "model.pool=gap"],
}
CAND_SEEDS = [0, 1, 2]
REUSE_STEP5 = True                # the "(step 5)" candidate: use its 3 seeds from results/B instead of retraining
RUN_SWEEP = True
SWEEP = {                         # name: overrides added to the best candidate; "base" = the best candidate itself
    "base":        [],
    "frozen":      ["model.train_blocks=0", "optim.freeze_epochs=0"],
    "blocks_2":    ["model.train_blocks=2"],
    "area_slices": ["data.slice_mode=area"],
    "strong_aug":  ["aug.rotate_deg=30", "aug.intensity=0.2", "aug.scale=[0.8, 1.2]"],
    "dropout_0.5": ["model.dropout=0.5", "optim.weight_decay=0.1"],
}
SWEEP_SEEDS = [0]
RUN_FUSION = True
FUSION_SEEDS = [0, 1, 2]
FUSION_EXTRA = []                 # extra overrides for the fusion model
FUSION_USE_BEST_SWEEP = False     # True: also add the best sweep entry's overrides (chosen on val)
TIME_BUDGET_H = 11.0
DEBUG = False
PUSH_RESULTS = False
NOTEBOOK_NAME = "step7"
'''),
    code(SETUP),
    code(HELPERS),
    code('''caches = check_caches(CACHE_VERSION)'''),
    md("## A. Which normalisation / backbone is best? (ViT-only, 3 seeds each)"),
    code(r'''import re
slug = lambda s: re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_")
cand_runs, cand_preds = {}, {}
for name, sets in CANDIDATES.items():
    if REUSE_STEP5 and "(step 5)" in name and repo_preds("vo_base_mae_kinetic_tumor_s*") is not None:
        cand_preds[name] = repo_preds("vo_base_mae_kinetic_tumor_s*")
        print(f"{name}: reused the 3 step-5 seeds from results/B"); continue
    dirs = []
    for s in CAND_SEEDS:
        if budget_left() < 1.0:
            print(f"{name} seed {s} skipped: time budget"); continue
        dirs.append(finetune("vo_base", s, sets, f"step7_cand_{slug(name)}_s{s}"))
    cand_runs[name], cand_preds[name] = dirs, preds_of(dirs)
first = next(iter(cand_preds))
tab = compare(cand_preds, first)
tab.insert(1, "train_auc", [np.nanmean([vo_train_auc(d) for d in cand_runs.get(k, [])]) if cand_runs.get(k) else np.nan
                            for k in tab.model])
tab.to_csv(f"{OUT}/step7_candidates.csv", index=False); display(tab.round(3))
BEST = tab.sort_values("auc", ascending=False).model.iloc[0]
BEST_SETS = CANDIDATES[BEST]
save_preds("step7_vitonly_best_ensemble", cand_preds[BEST])
note_runs("vitonly_best", cand_runs.get(BEST, []))
json.dump({"name": BEST, "overrides": BEST_SETS}, open(f"{OUT}/best_setting.json", "w"), indent=1)
print(f"BEST (on val): {BEST} -> {BEST_SETS}")
'''),
    md("## B. Point 1: regularisation of the best setting"),
    code(r'''sweep = {}
if RUN_SWEEP:
    for name, extra in SWEEP.items():
        for s in SWEEP_SEEDS:
            reuse = cand_runs.get(BEST, [])
            if name == "base" and s in CAND_SEEDS and CAND_SEEDS.index(s) < len(reuse):
                sweep.setdefault(name, []).append(reuse[CAND_SEEDS.index(s)]); continue   # same run as candidate A
            if budget_left() < 0.9:
                print(f"{name} seed {s} skipped: time budget"); continue
            sweep.setdefault(name, []).append(finetune("vo_base", s, BEST_SETS + extra, f"step7_sweep_{name}_s{s}"))
    note_runs("sweep", [d for ds in sweep.values() for d in ds])
    sp = {n: preds_of(ds) for n, ds in sweep.items()}
    tab = compare(sp, "base")
    tab.insert(1, "overrides", [" ".join(SWEEP[n]) or "(best candidate)" for n in tab.model])
    tab.insert(2, "train_auc", [np.nanmean([vo_train_auc(d) for d in sweep[n]]) for n in tab.model])
    tab.insert(3, "gap", tab.train_auc - tab.auc)
    tab.to_csv(f"{OUT}/step7_sweep_summary.csv", index=False); display(tab.round(3))
    best_sweep = tab.sort_values("auc", ascending=False).model.iloc[0]
    note_runs("sweep_best", sweep[best_sweep]); save_preds("step7_sweep_best", sp[best_sweep])
    if not RUNS_JSON.get("vitonly_best") and sweep.get("base"):
        note_runs("vitonly_best", sweep["base"])   # best setting was reused from step 5 (no checkpoint in git):
                                                   # the sweep's base run is that same setting, trained here
    print(f"best on val: {best_sweep} {SWEEP[best_sweep]}. Trust it only if delong_p < 0.05 vs base; "
          "confirm with SWEEP_SEEDS = [0, 1, 2]. gap = train AUC - val AUC (overfitting).")
'''),
    md("## C. Point 2: fusion with clinical data (our pipeline), overall / per cohort / within subtypes"),
    code(r'''if RUN_FUSION:
    fsets = BEST_SETS + list(FUSION_EXTRA)
    if FUSION_USE_BEST_SWEEP and sweep:
        fsets += [x for x in SWEEP[best_sweep] if x not in fsets]
    dirs = []
    for s in FUSION_SEEDS:
        if budget_left() < 0.9:
            print(f"fusion seed {s} skipped: time budget"); continue
        dirs.append(finetune("vo_fusion", s, fsets, f"step7_fusion_s{s}"))
    note_runs("fusion", dirs)
    fus = save_preds("step7_fusion_ensemble", preds_of(dirs))
    json.dump({"name": BEST, "overrides": BEST_SETS, "fusion_overrides": fsets}, open(f"{OUT}/best_setting.json", "w"), indent=1)
    models = {"B1 clinical + size (LR)": B1_VAL, "B0 clinical (LR)": B0_VAL, "F2 fusion, old pipeline (repo)": F2_V1,
              "B3 ViT, cache v2 (Akula)": AKULA_B3_V2, f"ViT-only ours: {BEST}": cand_preds[BEST],
              f"Fusion ours ({len(dirs)} seeds)": fus}
    tab = compare(models, "B1 clinical + size (LR)")
    tab.to_csv(f"{OUT}/step7_fusion_summary.csv", index=False); display(tab.round(3))
    print("\nAUC within subtypes (95% CI), all models on the same patients:")
    st = subtype_wide(models); st.to_csv(f"{OUT}/step7_fusion_by_subtype.csv"); display(st)
    print("\nAUC per cohort:")
    sc = subtype_wide(models, "cohort"); sc.to_csv(f"{OUT}/step7_fusion_by_cohort.csv"); display(sc)
'''),
    code(PUSH),
]

NB08 = [
    md("""# Step 8: statistics (point 3), leave-one-cohort-out (point 4), final test (point 4, OFF by default)
**Point 3, statistics** on the validation predictions of every model: AUC with DeLong 95% CI, AUPRC, Brier,
ECE, sensitivity / PPV / NPV at 90% specificity, the paired DeLong test vs the clinical baseline B1,
calibration (reliability) plots, and AUC within subtypes and cohorts. It reads the repo's committed results plus
the attached step-7 (and step-6) outputs.

**Point 4a, leave-one-cohort-out (LOCO):** for each cohort, our ViT-only and fusion models (the best setting
from step 7, read from its `best_setting.json`) are trained on the other two cohorts (early stopping on their
val), then score the held-out cohort's train + val patients, which they never saw. B1 is done the same way.

**Point 4b, the final test evaluation:** **once**, on the frozen final models, with thresholds from val.
`FINAL_TEST = False` by default. Agree with the team first (plan D-006: the test set is used once; every use
is logged). It needs the step-7 output attached (its checkpoints).

Kaggle setup: GPU T4 x2 (for LOCO), Internet ON. **+ Add Input**: the caches (`mnj-cache-ispy1/-ispy2/-duke`),
the code (`mnj-code-vaib` new version, or the `GITHUB_TOKEN` secret), and **your step-7 notebook's output**
(+ Add Input -> Your Work -> Notebooks)."""),
    params('''STEP = "step8"
CACHE_VERSION = None
RUN_STATS = True
REFERENCE = "B1 clinical + size (LR)"
MODELS = {   # name: run-folder name pattern (glob) under results/ of the repo or the attached outputs; seeds averaged
    "B1 clinical + size (LR)":              "b1_lr_s0_*",
    "B0 clinical (LR)":                     "b0_lr_s0_*",
    "B3 ViT, old pipeline":                 "b3_vit_s0_1009-1616_*",
    "B3 ViT, cache v2 (Akula)":             "b3_vit_s0_1019-0302_*",
    "B3 ViT, cache v2, 2 blocks (Akula)":   "b3_vit_s0_1019-0500_*",
    "F2 fusion, old pipeline":              "f2_attn_s0_1009-1605_*",
    "ViT-only ours, step 5 (mae+kinetic)":  "vo_base_mae_kinetic_tumor_s*",
    "ViT-only ours, best (step 7)":         "step7_vitonly_best_ensemble",
    "ViT-only ours, best regularised":      "step7_sweep_best",
    "Fusion ours (step 7)":                 "step7_fusion_ensemble",
}
RUN_LOCO = True
LOCO_MODELS = {"ViT-only ours": "vo_base", "Fusion ours": "vo_fusion"}
LOCO_SEED = 0
LOCO_SETS = None             # None = the best setting from the attached step-7 output; or a list of overrides
FINAL_TEST = False           # True ONCE, with the team's agreement
FINAL_CONFIRM = ""           # must be "I use the test set once" when FINAL_TEST = True
FINAL_MODELS = {             # name: "step:key" of runs.json written by step 7 (checkpoints from the attached output)
    "Fusion ours": "step7:fusion",
    "ViT-only ours, best": "step7:vitonly_best",
}
TIME_BUDGET_H = 11.0
DEBUG = False
PUSH_RESULTS = False
NOTEBOOK_NAME = "step8"
'''),
    code(SETUP),
    code(HELPERS),
] + NB08[4:6] + [md("## Point 4a: leave-one-cohort-out (our ViT-only and fusion models, B1)"), code(LOCO_OURS)] + NB08[8:]


# ------------------------------------------------------------------- steps 9-10 (professor, 2026-10-28)
ATTACH_FEAT = """**+ Add Input** (any cache works; the best one attached per cohort is used and printed):
- the caches, best first: **`mnj-cache2-ispy1/-ispy2/-duke`** (raw, step 2: nothing clipped, exact features), or
  Akula's **`mnj-cache-v2`** (uint8, 0.7 mm, less clipping), or `mnj-cache-ispy1/-ispy2/-duke` (uint8, clipped);
- the code: the `mnj-code-vaib` Dataset (upload the new zip as a **new version** first) or the `GITHUB_TOKEN` secret.

Run with `DEBUG = True` first (a few minutes, 40 patients per split) to check the notebook, then `DEBUG = False`
with **Save Version -> Save & Run All (Commit)**. Every step prints a timestamped `[...]` line, so the log shows
where it is and which patient or configuration failed. Results: Output tab, `results/<PERSON>/<step>/`."""

CACHES_CELL = r'''# ==== which cache is used for each cohort ====
from src.vitonly.slabs import find_caches as vo_find_caches, cache_label
VO_CACHES = vo_find_caches(["/kaggle/input", "/kaggle/working"], PREFER)
say(f"caches found: {len(VO_CACHES)} cohorts")
for c in COH:
    print(f"  {c:6s}", f"{cache_label(VO_CACHES[c])}  {VO_CACHES[c]}" if c in VO_CACHES else "MISSING -> left out", flush=True)
if not VO_CACHES:
    raise SystemExit("no cache attached: + Add Input -> mnj-cache2-* / mnj-cache-v2 / mnj-cache-*")
if any(cache_label(d).startswith("v1") for d in VO_CACHES.values()):
    print("NOTE: uint8 cache(s): the brightest enhancement is clipped, so intensity / PE features are underestimated. "
          "Raw mnj-cache2-* caches (step 2) are exact.", flush=True)
'''

NB09 = [
    md("""# Step 9: 2D / 3D / temporal tumour features, ComBat harmonisation, per-slice normalisation (CPU, ~30-60 min)
The professor's suggestions (2026-10-28), all in one table, no GPU needed:
1. **ComBat harmonisation** (`src/vitonly/combat.py`): removes the scanner / site shift of every feature.
   Batch = cohort (`BATCH`), covariates = HR + HER2 (so subtype biology is kept), **fitted on the training
   patients only** (inside every CV fold too). pCR is never a covariate: it is the label.
2. **2D features**: the slice with the largest enhancing tumour area: first-order statistics of 7 maps
   (pre, early, late, PE, SER, wash-in, wash-out), 2D shape, 2D GLCM texture.
3. **3D features**: the same over the whole tumour volume, with 3D shape and 3D GLCM texture.
4. **Temporal mapping of slices**: every tumour slice's pre -> early -> late curve gives per-slice kinetic
   numbers (enhancing area, PE, SER, wash-out fraction ...), aggregated over the slices (mean, std, max, top-3,
   slice-to-slice change).
5. **Normalise each slice separately**: `REFS = ["volume", "slice"]` extracts everything twice, with the
   intensity reference from the whole volume or from each slice on its own. PE, SER and shape are ratios and
   do not change.

Every set is scored with and without ComBat and with and without subtype, by 5-fold CV on train (rank by this)
and on val (confirmation), with the paired difference to the **subtype lookup (0.662)**, the number to beat.
`RESULTS.md` in the output has the tables ready to paste: does ComBat help, does per-slice help,
2D vs 3D vs temporal, does the image add to subtype, and the harmonisation check.

Kaggle setup: Accelerator **None** (CPU), Internet **ON**.
""" + ATTACH_FEAT),
    params('''STEP = "step9"
PREFER = "v2"                # cache format when several are attached: v2 = raw mnj-cache2-*, v1 = uint8
REFS = ["volume", "slice"]   # intensity reference: whole volume vs each slice on its own (professor)
SETS = ["kinetic16", "2d", "3d", "temporal", "2d+temporal", "3d+temporal", "2d+3d+temporal", "all"]
BATCH = "cohort"             # ComBat batch: cohort | protocol (cohort x pixel-size x slice-thickness groups)
ALSO_PROTOCOL = True         # also run ComBat with BATCH = "protocol" (reuses the extracted features, ~10 min)
JOBS = 4                     # CPU processes (Kaggle CPU sessions have 4 cores)
TIME_BUDGET_H = 11.0
DEBUG = False                # True: 40 patients per split, a few minutes, to check the notebook
PUSH_RESULTS = False
NOTEBOOK_NAME = "step9"
'''),
    code(SETUP),
    code(HELPERS),
    code(CACHES_CELL),
    md("## 1. Extract the features and score every configuration (batch = cohort)"),
    code(r'''FEAT = f"{OUT}/features_{BATCH}"
cmd = [sys.executable, "-m", "src.vitonly.features", "--out", FEAT, "--refs", *REFS, "--sets", *SETS,
       "--batch", BATCH, "--jobs", str(JOBS), "--prefer", PREFER, "--cache-root", "/kaggle/input", "/kaggle/working"]
if DEBUG: cmd += ["--limit", "40"]
say("1. feature extraction + scoring starts (progress every 100 patients, then every configuration)")
run_cmd(cmd)
RES = pd.read_csv(f"{FEAT}/results.csv")
PREDS = pd.read_csv(f"{FEAT}/val_preds.csv", dtype={"pid": str})
say(f"1. done: {len(RES)} rows in {FEAT}/results.csv")
'''),
    md("## 2. ComBat with a finer batch: acquisition protocol (pixel size x slice thickness within each cohort)"),
    code(r'''if ALSO_PROTOCOL and BATCH != "protocol":
    FEAT_P = f"{OUT}/features_protocol"
    cmd = [sys.executable, "-m", "src.vitonly.features", "--out", FEAT_P, "--refs", *REFS, "--sets", *SETS,
           "--batch", "protocol", "--features-from", FEAT, "--jobs", str(JOBS), "--prefer", PREFER,
           "--cache-root", "/kaggle/input", "/kaggle/working"]
    if DEBUG: cmd += ["--limit", "40"]
    say("2. protocol-batch ComBat starts (features reused from step 1)")
    run_cmd(cmd)
    RES_P = pd.read_csv(f"{FEAT_P}/results.csv")
    m = RES.merge(RES_P, on=["ref", "set", "combat", "subtype"], suffixes=("_cohort", "_protocol"))
    m = m[m.combat]
    print(m[["ref", "set", "subtype", "cv_auc_cohort", "cv_auc_protocol", "val_auc_cohort", "val_auc_protocol"]]
          .round(3).to_string(index=False))
else:
    say("2. skipped (ALSO_PROTOCOL = False)")
'''),
    md("## 3. Summary: the best configurations, plots, and the comparison with the team's models"),
    code(r'''cols = ["ref", "set", "combat", "subtype", "n_features", "cv_auc", "val_auc", "val_ci_lo", "val_ci_hi",
        "val_auc_within", "val_auc_duke", "val_auc_ispy1", "val_auc_ispy2", "vs_lookup", "vs_lookup_p"]
print("TOP 20 by CV AUC (rank by CV, val is the confirmation):")
print(RES[[c for c in cols if c in RES]].head(20).round(3).to_string(index=False))

hc = RES[RES.ref.isin(REFS) & ~RES.set.str.startswith("deep")]
fig, axes = plt.subplots(1, len(REFS), figsize=(7 * len(REFS), 4.5), squeeze=False)
for ax, ref in zip(axes[0], REFS):
    d = hc[hc.ref == ref].pivot_table(index="set", columns=["combat", "subtype"], values="cv_auc").reindex(SETS)
    d.columns = [f"{'ComBat' if cb else 'raw'}{' + subtype' if st else ''}" for cb, st in d.columns]
    d.plot.barh(ax=ax, width=0.8)
    lk = RES.loc[RES.set == "subtype_lookup", "val_auc"].iloc[0]
    ax.axvline(lk, color="k", ls="--", lw=1, label=f"subtype lookup (val) {lk:.3f}")
    ax.set_xlim(0.45, max(0.75, d.max().max() + 0.02)); ax.set_title(f"CV AUC, ref = {ref}"); ax.legend(fontsize=7)
plt.tight_layout(); plt.savefig(f"{OUT}/cv_auc_by_set.png", dpi=120); plt.show()

# best image-only and best image + subtype, against the team's models (paired DeLong on the shared val patients)
def as_preds(col):
    return PREDS[["pid", "cohort", "label"]].assign(prob=PREDS[col].values)
ok = RES[RES.ref.isin(REFS)]
best_img = ok[~ok.subtype].iloc[0]; best_sub = ok[ok.subtype].iloc[0]
key = lambda r: f"{r.ref}|{r.set}|{'combat' if r.combat else 'raw'}|{'+subtype' if r.subtype else 'image'}"
say(f"best image-only (by CV): {key(best_img)} | best image + subtype: {key(best_sub)}")
preds = {"B1 LR (clinical + size)": B1_VAL, "subtype lookup": as_preds("subtype_lookup"),
         "F2 fusion v1 (old cache)": F2_V1,
         f"features, image only: {key(best_img)}": as_preds(key(best_img)),
         f"features + subtype: {key(best_sub)}": as_preds(key(best_sub))}
CMP = compare(preds, "subtype lookup")
print(CMP.round(3).to_string(index=False))
CMP.to_csv(f"{OUT}/comparison_vs_team.csv", index=False)
print(subtype_wide({k: v for k, v in preds.items() if k.startswith("features")}).to_string())
'''),
    md("## 4. Results file\n`RESULTS_step9.md` = the tables of `features_cohort/RESULTS.md` + the comparison with the team's models."),
    code(r'''txt = open(f"{FEAT}/RESULTS.md").read()
from src.vitonly.features import md_table
txt += "\n## Best configurations vs the team's models (paired DeLong vs the subtype lookup)\n\n" + md_table(CMP) + "\n"
if ALSO_PROTOCOL and BATCH != "protocol":
    txt += ("\n## ComBat batch: cohort vs protocol (ComBat rows)\n\n"
            + md_table(m[["ref", "set", "subtype", "cv_auc_cohort", "cv_auc_protocol", "val_auc_cohort", "val_auc_protocol"]]) + "\n")
open(f"{OUT}/RESULTS_step9.md", "w").write(txt)
say(f"wrote {OUT}/RESULTS_step9.md -- download it from the Output tab (or PUSH_RESULTS)")
'''),
    code(PUSH.replace("if PUSH_RESULTS:", "if PUSH_RESULTS and not DEBUG:")),
]

NB10 = [
    md("""# Step 10: per-slice normalisation for the ViT + ComBat on ViT features (GPU, ~4-5 h)
The professor's "normalise each slice separately", tested on the deep models. Each per-slice method has a
**volume twin**, so each pair differs only in where the statistics come from:

| per slice (new) | volume twin | what it does |
|---|---|---|
| `slice_joint` | `joint_wide` | one 0.5/99.9 pct window for the 3 phases |
| `slice_pre` | `pre_ref` | log(1 + x / r), r = mean pre-contrast foreground |
| `slice_zscore` | `zscore` | z-score by the pre-contrast foreground |
| `slice_phase` | `per_phase` | each phase its own window: destroys the enhancement, ablation only |

1. **Probe** (frozen DINOv2 + MAE, ~30 min): every norm above, CV AUC on train + val AUC; per-slice vs twin.
2. **ComBat on the ViT features** (~10 min): the probe's patient embeddings, with and without ComBat and with
   and without subtype (same scoring as step 9). Attach the step-9 output to also get "ViT + 3d+temporal".
3. **Fine-tuning** (~0.4 h per run): DINOv2, 2 trainable blocks (Akula's best), each norm in `FT_NORMS` x
   `FT_SEEDS`. Reports the best-epoch val AUC **and the mean val AUC over epochs 5-15** (the honest number;
   the peak epoch is optimistic), per cohort (is Duke still at chance?) and paired tests per-slice vs twin.

Kaggle setup: Accelerator **GPU T4 x2**, Internet **ON**.
""" + ATTACH_FEAT + "\nOptional: **+ Add Input -> Your Work -> Notebooks -> your step-9 notebook** (for ViT + hand-crafted)."),
    params('''STEP = "step10"
PREFER = "v2"
RUN_PROBE = True
PROBE_BACKBONES = ["dinov2_b", "mae"]
PROBE_NORMS = ["joint_wide", "slice_joint", "pre_ref", "slice_pre", "zscore", "slice_zscore", "per_phase",
               "slice_phase", "early3", "kinetic"]
PROBE_CROPS = ["tumor"]
RUN_DEEP_COMBAT = True       # ComBat / subtype on the probe's embeddings
RUN_FT = True
FT_CONFIG = "vo_dinov2"      # DINOv2-B/14 (configs/vo_dinov2.yaml)
FT_NORMS = ["pre_ref", "slice_pre", "joint_wide", "slice_joint"]   # twins next to each other
FT_SEEDS = [0, 1]
FT_EXTRA = ["model.train_blocks=2", "data.crop=tumor"]           # Akula's best: 2 trainable blocks
TWINS = {"slice_joint": "joint_wide", "slice_pre": "pre_ref", "slice_zscore": "zscore", "slice_phase": "per_phase"}
TIME_BUDGET_H = 11.0
DEBUG = False                # True: probe on 40 patients, fine-tuning 2 epochs on 48 patients
PUSH_RESULTS = False
NOTEBOOK_NAME = "step10"
'''),
    code(SETUP),
    code(HELPERS),
    code(CACHES_CELL),
    md("## 1. Probe: frozen features for every normalisation, per-slice vs volume twin"),
    code(r'''PROBE_OUT = f"{OUT}/probe"
if RUN_PROBE:
    cmd = [sys.executable, "-m", "src.vitonly.probe", "--backbones", *PROBE_BACKBONES, "--norms", *PROBE_NORMS,
           "--crops", *PROBE_CROPS, "--prefer", PREFER, "--out", PROBE_OUT, "--cache-root", "/kaggle/input", "/kaggle/working"]
    if DEBUG: cmd += ["--limit", "40"]
    say("1. probe starts (progress every 100 patients)")
    run_cmd(cmd)
    PR = pd.read_csv(f"{PROBE_OUT}/probe_results.csv")
    PP = pd.read_csv(f"{PROBE_OUT}/probe_val_preds.csv", dtype={"pid": str})
    rows = []
    for (bb, crop, pool), g in PR[PR.backbone != "-"].groupby(["backbone", "crop", "pool"]):
        g = g.set_index("norm")
        for s, v in TWINS.items():
            if s in g.index and v in g.index:
                ks, kv = f"{bb}|{s}|{crop}|{pool}", f"{bb}|{v}|{crop}|{pool}"
                d = stats.paired_bootstrap_auc_diff(PP.label, PP[kv], PP[ks], n=1000)
                rows.append({"backbone": bb, "pool": pool, "crop": crop, "per_slice": s, "volume_twin": v,
                             "cv_twin": g.loc[v, "cv_auc"], "cv_slice": g.loc[s, "cv_auc"],
                             "cv_diff": g.loc[s, "cv_auc"] - g.loc[v, "cv_auc"],
                             "val_twin": g.loc[v, "val_auc"], "val_slice": g.loc[s, "val_auc"],
                             "val_diff": d["diff"], "val_diff_lo": d["ci"][0], "val_diff_hi": d["ci"][1], "p": d["p"]})
    TWIN_PROBE = pd.DataFrame(rows)
    TWIN_PROBE.to_csv(f"{OUT}/probe_per_slice_vs_volume.csv", index=False)
    print("per-slice minus volume twin (positive = per-slice better; CV on train is the low-noise number):")
    print(TWIN_PROBE.round(3).to_string(index=False))
    print("\ntop 10 probe rows by CV AUC:")
    print(PR.head(10)[["backbone", "norm", "crop", "pool", "cv_auc", "val_auc", "val_ci_lo", "val_ci_hi",
                       "val_auc_within"]].round(3).to_string(index=False))
else:
    say("1. probe skipped")
'''),
    md("## 2. ComBat (+ subtype) on the ViT features"),
    code(r'''DEEP_OUT = f"{OUT}/deep_combat"
if RUN_DEEP_COMBAT and os.path.isdir(PROBE_OUT):
    npz = sorted(glob.glob(f"{PROBE_OUT}/features_*.npz"))
    step9 = sorted(glob.glob("/kaggle/input/**/features_cohort/features_volume.csv", recursive=True))
    cmd = [sys.executable, "-m", "src.vitonly.features", "--out", DEEP_OUT, "--embeddings", *npz, "--prefer", PREFER,
           "--cache-root", "/kaggle/input", "/kaggle/working", "--jobs", "4"]
    if step9:
        say(f"2. step-9 features found ({step9[0]}): also scoring ViT + 3d+temporal")
        cmd += ["--features-from", os.path.dirname(step9[0]), "--refs", "volume", "--sets", "3d+temporal"]
    else:
        say("2. no step-9 output attached: ViT features only")
        cmd += ["--only-embeddings"]
    if DEBUG: cmd += ["--limit", "40"]
    run_cmd(cmd)
    DEEP = pd.read_csv(f"{DEEP_OUT}/results.csv")
    print(DEEP.head(20)[["ref", "set", "combat", "subtype", "cv_auc", "val_auc", "val_auc_within", "vs_lookup",
                         "vs_lookup_p"]].round(3).to_string(index=False))
else:
    say("2. skipped (RUN_DEEP_COMBAT = False or no probe output)")
'''),
    md("## 3. Fine-tuning DINOv2 with per-slice vs volume normalisation"),
    code(r'''def epoch_mean(d, lo=5, hi=15):
    """Mean val AUC over epochs lo..hi of a run (log.csv): less optimistic than the best epoch."""
    lg = pd.read_csv(f"{d}/log.csv")
    w = lg[(lg.epoch >= lo) & (lg.epoch <= hi)]
    return float(w.val_auc.mean()) if len(w) else float(lg.val_auc.mean())

FT_RUNS, FT_ROWS = {}, []
if RUN_FT:
    for norm in FT_NORMS:
        for seed in FT_SEEDS:
            if budget_left() < 0.6:
                say(f"3. time budget nearly used: skipping {norm} seed {seed}"); continue
            say(f"3. fine-tune {FT_CONFIG} norm={norm} seed={seed} ({len(FT_RUNS)} runs done)")
            try:
                d = finetune(FT_CONFIG, seed, [f"data.norm={norm}", *FT_EXTRA], label=f"ft_{norm}_s{seed}")
            except Exception as e:                       # one failed run must not lose the others
                say(f"3. FAILED {norm} seed {seed}: {type(e).__name__}: {e}"); continue
            m = json.load(open(f"{d}/metrics.json"))
            FT_RUNS.setdefault(norm, []).append(d)
            FT_ROWS.append({"norm": norm, "seed": seed, "best_epoch": m["best_epoch"], "val_auc_best": m["val"]["auc"],
                            "val_auc_ep5_15": epoch_mean(d), "train_auc": m["val"].get("train_auc", np.nan),
                            **{f"val_{c}": v["auc"] for c, v in m["val"]["by_cohort"].items()}})
            say(f"3. {norm} s{seed}: best-epoch val {FT_ROWS[-1]['val_auc_best']:.3f}, "
                f"epochs 5-15 mean {FT_ROWS[-1]['val_auc_ep5_15']:.3f}, train {FT_ROWS[-1]['train_auc']:.3f}")
            pd.DataFrame(FT_ROWS).to_csv(f"{OUT}/finetune_runs.csv", index=False)
            note_runs(f"ft_{norm}", FT_RUNS[norm])
    FT = pd.DataFrame(FT_ROWS)
    if len(FT):
        print(FT.round(3).to_string(index=False))
        print("\nmean over seeds:")
        print(FT.groupby("norm").mean(numeric_only=True).drop(columns="seed").round(3).to_string())
else:
    say("3. fine-tuning skipped")
'''),
    code(r'''FT_PREDS, FT_CMP = {}, None
for norm, dirs in FT_RUNS.items():
    FT_PREDS[f"DINOv2 {norm} ({len(dirs)} seeds)"] = save_preds(f"ft_{norm}_ensemble", preds_of(dirs))
if FT_PREDS:
    FT_CMP = compare({"B1 LR (clinical + size)": B1_VAL, **FT_PREDS}, "B1 LR (clinical + size)")
    print(FT_CMP.round(3).to_string(index=False))
    rows = []
    for s, v in TWINS.items():
        ks = [k for k in FT_PREDS if f" {s} (" in k]; kv = [k for k in FT_PREDS if f" {v} (" in k]
        if ks and kv:
            a, b = ev.align({"v": FT_PREDS[kv[0]], "s": FT_PREDS[ks[0]]}).values()
            dl = ev.delong(a.label, a.prob, b.prob)
            rows.append({"per_slice": s, "volume_twin": v, "auc_twin": stats.auc(a.label, a.prob),
                         "auc_slice": stats.auc(b.label, b.prob), "diff": dl["diff"], "ci_lo": dl["ci"][0],
                         "ci_hi": dl["ci"][1], "delong_p": dl["p"]})
    FT_TWINS = pd.DataFrame(rows)
    print("\nfine-tuned, seed ensembles: per-slice minus volume twin (paired DeLong)")
    print(FT_TWINS.round(3).to_string(index=False))
    FT_TWINS.to_csv(f"{OUT}/finetune_per_slice_vs_volume.csv", index=False)
    print(subtype_wide(FT_PREDS, by="cohort").to_string())
'''),
    md("## 4. Results file"),
    code(r'''from src.vitonly.features import md_table
parts = [f"# Step 10 results: per-slice normalisation for the ViT, ComBat on ViT features ({time.strftime('%Y-%m-%d %H:%M')})", ""]
if RUN_PROBE and os.path.isdir(PROBE_OUT):
    parts += ["## Probe (frozen backbones): per-slice minus volume twin", "", md_table(TWIN_PROBE), ""]
if os.path.exists(f"{DEEP_OUT}/RESULTS.md"):
    parts += [open(f"{DEEP_OUT}/RESULTS.md").read().replace("# Step 9 results", "## ComBat on ViT features (from step 9 code)"), ""]
if FT_ROWS:
    parts += ["## Fine-tuned DINOv2 (2 blocks): every run", "", md_table(pd.DataFrame(FT_ROWS)), ""]
if FT_CMP is not None:
    parts += ["## Fine-tuned seed ensembles vs B1 (paired DeLong)", "", md_table(FT_CMP), "",
              "## Fine-tuned: per-slice minus volume twin", "", md_table(FT_TWINS), ""]
open(f"{OUT}/RESULTS_step10.md", "w").write("\n".join(parts) + "\n")
say(f"wrote {OUT}/RESULTS_step10.md")
'''),
    code(PUSH.replace("if PUSH_RESULTS:", "if PUSH_RESULTS and not DEBUG:")),
]


# ------------------------------------------------------------- steps 11-13 (2026-11-04, after steps 9-10)
SETUP_NEW = r'''# ==== SETUP (do not edit): get the repo code, install requirements ====
import base64, glob, json, os, shutil, subprocess, sys, zipfile
if PERSON not in ("A", "B", "C"):           # only names the results folder
    PERSON = "vaib"
    print('PERSON not set: results go to results/vaib/ (set PERSON = "A", "B" or "C" to change)')
NEEDS = "src/vitonly/rcv.py"               # the steps 11-13 code (in the mnj-code-vaib zip made on 2026-11-04 or later)
_tok = None
try:
    from kaggle_secrets import UserSecretsClient
    _tok = UserSecretsClient().get_secret("GITHUB_TOKEN")
except Exception as e:
    print("no GITHUB_TOKEN secret attached to this notebook (fine if the mnj-code-vaib Dataset is attached):",
          type(e).__name__)

def git(*args, cwd="/tmp/repo"):
    """git with the token as a one-off header (never stored in .git/config or the output)."""
    if not _tok:
        raise RuntimeError("no GITHUB_TOKEN secret: git push/pull is not available")
    hdr = "Authorization: Basic " + base64.b64encode(f"x-access-token:{_tok}".encode()).decode()
    r = subprocess.run(["git", "-c", f"http.extraHeader={hdr}", *args], cwd=cwd, capture_output=True, text=True)
    out = (r.stdout + r.stderr).replace(_tok, "***")
    if r.returncode:
        raise RuntimeError(f"git {args[0]} failed:\n{out}")
    return out

def _find_code():
    """An attached code Dataset that already has the steps 11-13 code (an unpacked folder or the uploaded zip)."""
    hits = [h for d in range(1, 8) for h in glob.glob("/kaggle/input/" + "*/" * d + NEEDS)]
    if not hits:
        for z in [z for d in range(1, 6) for z in glob.glob("/kaggle/input/" + "*/" * d + "mnj-code-vaib*.zip")]:
            zipfile.ZipFile(z).extractall("/tmp/code_zip")
        hits = glob.glob("/tmp/code_zip/**/" + NEEDS, recursive=True)
    return os.path.dirname(os.path.dirname(os.path.dirname(hits[0]))) if hits else None

shutil.rmtree("/tmp/repo", ignore_errors=True)
code_root = _find_code()
if code_root:                               # 1) the attached code Dataset with the new code wins
    shutil.copytree(code_root, "/tmp/repo")
    print("code: attached Dataset", code_root)
elif _tok:                                  # 2) or clone the branch from GitHub
    git("clone", "--quiet", "--depth", "1", "--branch", GIT_TAG, f"https://github.com/{REPO}.git", "/tmp/repo", cwd="/tmp")
    print("code: GitHub", REPO, GIT_TAG, git("log", "-1", "--format=%h %s"))
    if not os.path.exists(f"/tmp/repo/{NEEDS}"):
        raise SystemExit(f"branch {GIT_TAG} has no steps 11-13 code ({NEEDS}). Attach the NEW mnj-code-vaib zip "
                         "(+ Add Input -> Your Datasets -> mnj-code-vaib, latest version), or set GIT_TAG to a branch with it.")
else:
    print("attached inputs:")
    for root, dirs, files in os.walk("/kaggle/input"):
        if root.count("/") <= 5:
            print("  ", root, dirs[:6], files[:4])
        else:
            dirs[:] = []
    raise SystemExit(
        "\nThe notebook can't find the steps 11-13 code. Upload the new mnj-code-vaib.zip as a NEW VERSION of the\n"
        "mnj-code-vaib Dataset, then + Add Input -> Your Datasets -> mnj-code-vaib (latest version) and Run All again.")
os.chdir("/tmp/repo")
sys.path.insert(0, "/tmp/repo")         # so `from src...` works in this kernel
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r", "requirements-kaggle.txt"], check=True)
for pkg in EXTRA_PIP:                   # optional extras: a failed install is reported, never fatal
    r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", pkg], capture_output=True, text=True)
    print(f"pip install {pkg}:", "ok" if r.returncode == 0 else "FAILED (the step that needs it is skipped)\n" + r.stderr[-500:])
import torch; print("torch", torch.__version__, "| GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none")
if NEEDS_GPU and not DEBUG and not torch.cuda.is_available():
    raise SystemExit("\nNO GPU: this notebook runs a ViT / 3D CNN, which takes many hours on the CPU (a ViT on every "
                     "tumour slice: ~12 h instead of ~10 min).\nSession options (right panel) -> Accelerator -> GPU T4 x2, "
                     "then Run All again. (DEBUG = True is allowed on the CPU.)")
'''

ATTACH_NEW = """**+ Add Input**:
- the caches (the best one attached per cohort is used and printed): **`mnj-cache2-ispy1/-ispy2/-duke`** (raw,
  step 2: nothing clipped) if you have them, else `mnj-cache-v2` or `mnj-cache-ispy1/-ispy2/-duke` (uint8, clipped:
  the code works, but the brightest enhancement is lost);
- the code: the **`mnj-code-vaib` Dataset, NEW version** (the zip made on 2026-11-04 or later has the steps 11-13
  code; the setup cell stops with a clear message if the attached code is older).

Run with `DEBUG = True` first (a few minutes, 40 patients per split) to check the notebook, then `DEBUG = False`
with **Save Version -> Save & Run All (Commit)**. Every step prints a timestamped `[...]` line. Results: Output tab,
`results/<PERSON>/<step>/`. Background and rationale: `docs/03_methods/STEPS_11_13.md`."""

COMPARE_TEAM = r'''# ---- the best configurations against the team's models on val (paired DeLong vs the subtype lookup) ----
def as_preds(frame, col):
    return frame[["pid", "cohort", "label"]].assign(prob=frame[col].values)
preds = {"B1 LR (clinical + size)": B1_VAL, "subtype lookup": as_preds(VAL, "subtype_lookup"),
         "F2 fusion v1 (old cache)": F2_V1}
preds.update({f"{STEP}: {name}": as_preds(VAL, col) for name, col in BEST.items() if col in VAL})
CMP = compare(preds, "subtype lookup")
print(CMP.round(3).to_string(index=False))
CMP.to_csv(f"{OUT}/comparison_vs_team.csv", index=False)
ours = {k: v for k, v in preds.items() if k.startswith(STEP)}
if ours:
    print("\nper subtype (val):"); print(subtype_wide(ours).to_string())
    print("\nper cohort (val):"); print(subtype_wide(ours, by="cohort").to_string())
'''

NB11 = [
    md("""# Step 11: steps 9 + 10 fixed and combined (GPU T4, ~1-1.5 h)
One notebook that keeps what worked in steps 9 and 10 and fixes what did not. Every fix is scored against the
thing it replaces, on the same patients, so each one can be defended on its own.

| problem in steps 9 / 10 | fix here | evidence |
|---|---|---|
| intensities divided by one number per patient: coil bias field and scanner histogram differences stay | **N4 bias-field correction + Nyul piecewise-linear histogram standardisation** (one mapping per patient, from the pre-contrast image, applied to all 3 phases so the enhancement is kept; standard scale learned on train only) | most robust normalisation for breast-MRI radiomics in a pCR study (arXiv 2406.01736) |
| tumour = raw PE >= 0.7 threshold in the box: specks of parenchyma / vessels | **one cleaned mask rule for every cohort** (largest components, holes filled); Dice vs the I-SPY masks reported | `src/vitonly/roi.py` |
| only the tumour was described | **peritumoral rings 0-3 / 3-6 / 6-9 / 9-12 mm** | Braman 2017: intra + peritumoral, AUC 0.74 on an independent test set |
| tumour treated as one homogeneous blob | **habitats**: kinetic sub-regions (curve type x enhancement), fractions, entropy, rim vs core | DCE habitat imaging, two-centre externally validated pCR study |
| ViT saw 8 central slices, plain mean | **every tumour slice**, weighted by its tumour area, `sub` input (best probe setting) | step 10 probe; tumour edge carries the peritumoral signal |
| ViT + hand-crafted fusion never ran (step-9 output not attached) | **both in one run**, ViT reduced to 32 PCA components inside each fold | |
| one 5-fold CV + 177 val patients (CI +-0.08) | **5 x repeated 5-fold CV, C tuned by an inner CV, out-of-fold AUC on all ~1,100 train patients**, per subtype and per cohort | `src/vitonly/rcv.py` |
| image never added to subtype | every set also scored **+subtype** and **per subtype** (one model per HR/HER2 subtype) | Braman 2017; I-SPY2 subtype-specific models |

Kaggle setup: Accelerator **GPU T4 x2** (the radiomics part is CPU, the ViT part needs the GPU), Internet **ON**.
""" + ATTACH_NEW + "\nRun order: steps 11 and 12 are independent (run them in parallel); step 13 uses both outputs."),
    params('''STEP = "step11"
PREFER = "v2"                # cache format when several are attached: v2 = raw mnj-cache2-*, v1 = uint8
USE_N4 = True                # N4 bias-field correction before Nyul (needs SimpleITK, installed below)
RUN_VIT = True               # frozen DINOv2 on every tumour slice (GPU)
BACKBONE = "dinov2_b"
VIT_NORM = "sub"             # log pre / wash-in / wash-out channels: the best CV setting of the 74-setting probe
MAX_SLICES = 32
MODES = ["image", "+subtype", "per_subtype"]
COMBAT = True                # also score every set with ComBat (batch = acquisition protocol, fitted inside each fold)
REPEATS = 5                  # repeated 5-fold CV (DEBUG uses 2)
JOBS = 4                     # CPU processes
EXTRA_PIP = ["SimpleITK"]
NEEDS_GPU = RUN_VIT          # the ViT part needs the GPU (a DEBUG run may use the CPU)
TIME_BUDGET_H = 11.0
DEBUG = False                # True: 40 patients per split, 2 CV repeats: a few minutes, to check the notebook
PUSH_RESULTS = False
NOTEBOOK_NAME = "step11"
'''),
    code(SETUP_NEW),
    code(HELPERS),
    code(CACHES_CELL),
    md("""## 1. Radiomics 2.0 (CPU, ~30-45 min)
Pass 1: N4 bias field (estimated on the pre-contrast slab) and the Nyul landmarks of every patient; the standard
scale is the mean over the training patients. Pass 2: the cleaned tumour mask and every feature block:
`kin_` (step 9's 16 kinetic numbers), `t9_` (3D tumour radiomics with step 9's normalisation), `tn_` (the same with
N4 + Nyul), `peri_` (rings), `hab_` (habitats), `vol_` (tumour size from our mask, comparable across cohorts)."""),
    code(r'''R2 = f"{OUT}/radiomics2"
cmd = [sys.executable, "-m", "src.vitonly.radiomics2", "--out", R2, "--jobs", str(JOBS), "--prefer", PREFER,
       "--cache-root", "/kaggle/input", "/kaggle/working"]
if not USE_N4: cmd.append("--no-n4")
if DEBUG: cmd += ["--limit", "40"]
say("1. radiomics 2.0 starts (pass 1: N4 + Nyul landmarks, pass 2: features; progress every 100 patients)")
run_cmd(cmd)
FEAT = pd.read_csv(f"{R2}/features.csv", dtype={"pid": str})
QC = pd.read_csv(f"{R2}/qc.csv", dtype={"pid": str})
blocks = {p: sum(c.startswith(p) for c in FEAT.columns) for p in ("kin_", "t9_", "tn_", "peri_", "hab_", "vol_")}
say(f"1. done: {len(FEAT)} patients, feature blocks {blocks}, N4 applied to {int(QC.qc_n4.sum())}/{len(QC)}")
q = QC.dropna(subset=["qc_dice_clean"])
if len(q):
    print("Dice of our tumour mask with the shipped I-SPY masks (cleaned rule vs step 9's raw threshold):")
    print(q.groupby("cohort")[["qc_dice_clean", "qc_dice_step9"]].agg(["mean", "median"]).round(3).to_string())
    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.hist([q.qc_dice_step9, q.qc_dice_clean], bins=20, range=(0, 1), label=["step-9 threshold mask", "cleaned mask (steps 11-13)"])
    ax.set_xlabel("Dice with the shipped I-SPY mask"); ax.set_ylabel("patients"); ax.legend(fontsize=8)
    plt.tight_layout(); plt.savefig(f"{OUT}/mask_dice.png", dpi=120); plt.show()
'''),
    md("""## 2. Frozen DINOv2 on every tumour slice (GPU, ~5-10 min)
Up to `MAX_SLICES` slices per patient, evenly spaced over the tumour; each slice keeps its tumour area (for the
area-weighted mean) and its position. The same embeddings also give step 10's choice (8 central slices, plain mean)
for a like-for-like comparison."""),
    code(r'''EMB_DIR = f"{OUT}/embeddings"
EMB = f"{EMB_DIR}/slices_{BACKBONE}_{VIT_NORM}.npz"
if RUN_VIT:
    cmd = [sys.executable, "-m", "src.vitonly.slice_embed", "--out", EMB_DIR, "--backbone", BACKBONE, "--norm", VIT_NORM,
           "--max-slices", str(MAX_SLICES), "--prefer", PREFER, "--cache-root", "/kaggle/input", "/kaggle/working"]
    if DEBUG: cmd += ["--limit", "40"]
    if DEBUG and not torch.cuda.is_available(): cmd.append("--cpu")      # quick check without a GPU
    say("2. DINOv2 embeddings of every tumour slice start (progress every 100 patients)")
    run_cmd(cmd)
else:
    say("2. skipped (RUN_VIT = False): the ViT feature sets are left out")
'''),
    md("""## 3. Score every feature set (repeated nested CV)
Feature sets: `kin16` (step 9 best) -> `tumour_s9norm` -> `tumour_n4nyul` -> `tumour+peri` -> `radiomics2` (+ habitats)
-> `radiomics2+kin16`; `vit_mid8` (step 10 style) -> `vit_all`; `combined` (radiomics2 + kin16 + vit_all); and
`volume_only`. Each x subtype mode (`image`, `+subtype`, `per_subtype`) x ComBat (off / on)."""),
    code(r'''SC = f"{OUT}/scores"
cmd = [sys.executable, "-m", "src.vitonly.step11", "--features", R2, "--out", SC, "--modes", *MODES,
       "--repeats", str(2 if DEBUG else REPEATS), "--jobs", str(JOBS)]
if RUN_VIT and os.path.exists(EMB): cmd += ["--embeddings", EMB]
if not COMBAT: cmd.append("--no-combat")
say("3. scoring starts (one line per configuration, then the paired comparisons)")
run_cmd(cmd)
RES = pd.read_csv(f"{SC}/results.csv")
CMPS = pd.read_csv(f"{SC}/comparisons.csv")
OOF = pd.read_csv(f"{SC}/oof_preds.csv", dtype={"pid": str})
VAL = pd.read_csv(f"{SC}/val_preds.csv", dtype={"pid": str})
RES["combat"] = RES.combat.astype(str).str.lower() == "true"
say(f"3. done: {len(RES)} rows in {SC}/results.csv")
'''),
    md("## 4. Summary: which setting is best, and did each fix help?"),
    code(r'''cols = ["set", "mode", "combat", "n_features", "cv_auc", "cv_auc_sd", "oof_auc", "oof_within_subtype",
        "oof_within_cohort", "val_auc", "val_ci_lo", "val_ci_hi", "val_within_subtype", "oof_vs_lookup", "oof_vs_lookup_p"]
print("TOP 15 by CV AUC (rank by CV; OOF = all train patients; val = the 177-patient confirmation):")
print(RES[[c for c in cols if c in RES]].head(15).round(3).to_string(index=False))

order = ["kin16", "volume_only", "tumour_s9norm", "tumour_n4nyul", "tumour+peri", "radiomics2", "radiomics2+kin16",
         "vit_mid8", "vit_all", "combined"]
r = RES[(RES.set != "subtype_lookup") & (~RES.combat)]
piv = r.pivot_table(index="set", columns="mode", values="oof_auc").reindex([s for s in order if s in set(r.set)])
lk = float(RES.loc[RES.set == "subtype_lookup", "oof_auc"].iloc[0])
ax = piv.plot.barh(figsize=(8, 5), width=0.8)
ax.axvline(lk, color="k", ls="--", lw=1, label=f"subtype lookup {lk:.3f}")
ax.set_xlim(0.45, max(0.8, float(np.nanmax(piv.values)) + 0.02)); ax.set_xlabel("out-of-fold AUC (all train patients)")
ax.legend(fontsize=8); plt.tight_layout(); plt.savefig(f"{OUT}/oof_auc_by_set.png", dpi=120); plt.show()

print("\nDid each fix help? b - a on the same patients (OOF = all train patients, val = 177):")
print(CMPS[["comparison", "oof_auc_a", "oof_auc_b", "oof_diff", "oof_p", "val_auc_a", "val_auc_b", "val_diff", "val_p"]]
      .round(3).to_string(index=False))

ok = RES[RES.set != "subtype_lookup"]
key = lambda row: f"{row['set']}|{row['mode']}|{'combat' if row['combat'] else 'raw'}"
BEST = {f"best {m}": key(ok[ok["mode"] == m].iloc[0]) for m in MODES if (ok["mode"] == m).any()}
say("best per subtype mode (by CV): " + ", ".join(f"{k} = {v}" for k, v in BEST.items()))
''' + "\n" + COMPARE_TEAM),
    md("## 5. Results file\n`RESULTS_step11.md` = the scoring report (`scores/RESULTS.md`) + the comparison with the team's models."),
    code(r'''from src.vitonly.rcv import md_table
txt = open(f"{SC}/RESULTS.md").read()
txt += "\n## Best configurations vs the team's models (val, paired DeLong vs the subtype lookup)\n\n" + md_table(CMP) + "\n"
open(f"{OUT}/RESULTS_step11.md", "w").write(txt)
say(f"wrote {OUT}/RESULTS_step11.md -- download it from the Output tab (or PUSH_RESULTS)")
'''),
    code(PUSH.replace("if PUSH_RESULTS:", "if PUSH_RESULTS and not DEBUG:")),
]

NB12 = [
    md("""# Step 12: Medical Slice Transformer on every tumour slice (GPU T4, ~45-75 min)
Step 10 fine-tuned DINOv2 end to end on 2D slices: the best epoch was 1-2, train AUC only 0.64, each run ~12
GPU-minutes, val 0.61 (below the subtype lookup). The **Medical Slice Transformer** (Mueller-Franzes et al., Sci Rep
2025: AUC 0.94 vs 0.91 for a 3D ResNet on breast MRI) keeps a 2D DINOv2 per slice and learns how to combine the
slices with one transformer layer. Here:

1. **Embeddings**: frozen DINOv2 on every tumour slice (up to 32), `sub` input, plus 4 augmented views per slice
   (crop scale, flips, rotations, intensity), so the small model trained on top still sees augmentation.
2. **Slice models** (only these are trained; minutes per model, so each is cross-validated 3 x 5 times):
   - `mean`: masked mean of the slice tokens (step 10's averaging, but all slices and trainable)
   - `attn_mil`: gated attention pooling: learned per-slice weights, saved for inspection
   - `mst`: [CLS] + 1 transformer layer: the MST design
   - `mst_noaux`: MST without the auxiliary HR / HER2 heads (multi-task ablation)
   - `mst_subtype`: MST with the subtype one-hot fed to the head (subtype-aware deep model)
   Every slice token also carries its position in the tumour and its tumour area (from our cleaned mask).
3. **Evaluation**: the same repeated outer CV as steps 11 and 13 (OOF AUC on all train patients, per subtype /
   cohort), early stopping on an inner 15% split of each training fold; val = the mean of all fold models.

Kaggle setup: Accelerator **GPU T4 x2**, Internet **ON**.
""" + ATTACH_NEW),
    params('''STEP = "step12"
PREFER = "v2"
BACKBONE = "dinov2_b"
VIT_NORM = "sub"
N_AUG = 4                    # augmented views per slice (+ the clean one)
MAX_SLICES = 32
VARIANTS = ["mean", "attn_mil", "mst", "mst_noaux", "mst_subtype"]
REPEATS = 3                  # outer CV repeats per variant (x 5 folds)
EPOCHS = 40                  # maximum epochs (early stopping on an inner 15% split of each training fold)
EXTRA_PIP = []
NEEDS_GPU = True             # DINOv2 on every tumour slice x 5 views: GPU (a DEBUG run may use the CPU)
TIME_BUDGET_H = 11.0
DEBUG = False                # True: 40 patients per split, 1 augmented view, 1 repeat, 5 epochs
PUSH_RESULTS = False
NOTEBOOK_NAME = "step12"
'''),
    code(SETUP_NEW),
    code(HELPERS),
    code(CACHES_CELL),
    md("## 1. Frozen DINOv2 embeddings of every tumour slice, with augmented views (GPU, ~15-25 min)"),
    code(r'''EMB_DIR = f"{OUT}/embeddings"
EMB = f"{EMB_DIR}/slices_{BACKBONE}_{VIT_NORM}.npz"
cmd = [sys.executable, "-m", "src.vitonly.slice_embed", "--out", EMB_DIR, "--backbone", BACKBONE, "--norm", VIT_NORM,
       "--n-aug", str(1 if DEBUG else N_AUG), "--max-slices", str(MAX_SLICES), "--prefer", PREFER,
       "--cache-root", "/kaggle/input", "/kaggle/working"]
if DEBUG: cmd += ["--limit", "40"]
if DEBUG and not torch.cuda.is_available(): cmd.append("--cpu")          # quick check without a GPU
say("1. embeddings start (progress every 100 patients)")
run_cmd(cmd)
'''),
    md("## 2. Train and cross-validate every slice model"),
    code(r'''SC = f"{OUT}/mst"
cmd = [sys.executable, "-m", "src.vitonly.mst", "--embeddings", EMB, "--out", SC, "--variants", *VARIANTS,
       "--repeats", str(1 if DEBUG else REPEATS), "--epochs", str(5 if DEBUG else EPOCHS)]
say("2. slice models start (a line every 5 folds and per variant)")
run_cmd(cmd)
RES = pd.read_csv(f"{SC}/results.csv")
CMPS = pd.read_csv(f"{SC}/comparisons.csv")
VAL = pd.read_csv(f"{SC}/val_preds.csv", dtype={"pid": str})
say(f"2. done: {len(RES)} rows in {SC}/results.csv")
'''),
    md("## 3. Summary: which slice model is best, and what do the attention weights look at?"),
    code(r'''cols = ["variant", "best_epoch", "cv_auc", "cv_auc_sd", "oof_auc", "oof_within_subtype", "oof_within_cohort",
        "val_auc", "val_ci_lo", "val_ci_hi", "val_within_subtype", "val_her2pos", "val_hrpos_her2neg", "val_tn",
        "oof_vs_lookup", "oof_vs_lookup_p"]
print(RES[[c for c in cols if c in RES]].round(3).to_string(index=False))
r = RES.set_index("variant")
ax = r[["oof_auc", "val_auc"]].drop(index="subtype_lookup", errors="ignore").plot.barh(figsize=(7, 4), width=0.8)
ax.axvline(float(r.loc["subtype_lookup", "oof_auc"]), color="k", ls="--", lw=1, label="subtype lookup (OOF)")
ax.set_xlim(0.45, 0.8); ax.legend(fontsize=8); plt.tight_layout(); plt.savefig(f"{OUT}/auc_by_variant.png", dpi=120); plt.show()
print("\nPaired comparisons (b - a):")
print(CMPS[["comparison", "oof_auc_a", "oof_auc_b", "oof_diff", "oof_p", "val_auc_a", "val_auc_b", "val_diff", "val_p"]]
      .round(3).to_string(index=False))
if os.path.exists(f"{SC}/attention_val.csv"):          # which slices does attention-MIL look at?
    from src.vitonly.slice_embed import load
    att, E = pd.read_csv(f"{SC}/attention_val.csv", dtype={"pid": str}), load(EMB)
    pos = {p: i for i, p in enumerate(E["pid"].astype(str))}
    show = [p for p in att.pid.unique() if p in pos][:6]
    if show:
        fig, axes = plt.subplots(1, len(show), figsize=(3 * len(show), 2.8), squeeze=False)
        for ax, p in zip(axes[0], show):
            a, b = E["offsets"][pos[p]], E["offsets"][pos[p] + 1]
            w = att[att.pid == p].weight.to_numpy()
            area = E["area"][a:b] / max(E["area"][a:b].max(), 1)
            ax.bar(range(len(w)), w, label="attention"); ax.plot(range(len(area)), area * w.max(), "r.-", label="tumour area (scaled)")
            ax.set_title(p, fontsize=8); ax.set_xlabel("tumour slice")
        axes[0][0].legend(fontsize=7); plt.tight_layout(); plt.savefig(f"{OUT}/attention_examples.png", dpi=120); plt.show()
ok = RES[RES.variant != "subtype_lookup"].sort_values("cv_auc", ascending=False)
BEST = {f"{v}": v for v in ok.variant.head(3)}
say("top 3 variants by CV: " + ", ".join(BEST))
''' + "\n" + COMPARE_TEAM),
    md("## 4. Results file"),
    code(r'''from src.vitonly.rcv import md_table
txt = open(f"{SC}/RESULTS.md").read()
txt += "\n## Best variants vs the team's models (val, paired DeLong vs the subtype lookup)\n\n" + md_table(CMP) + "\n"
open(f"{OUT}/RESULTS_step12.md", "w").write(txt)
say(f"wrote {OUT}/RESULTS_step12.md -- download it from the Output tab (or PUSH_RESULTS)")
'''),
    code(PUSH.replace("if PUSH_RESULTS:", "if PUSH_RESULTS and not DEBUG:")),
]

NB13 = [
    md("""# Step 13: self-supervised 3D encoder + subtype-aware stacking (GPU T4, ~1-1.5 h)
Two ideas that use the data differently from every earlier step:

1. **Self-supervised pretraining (SimCLR) of a 3D CNN** on every cached BreastDCEDL patient of the train and val
   splits, **including the Duke patients without a pCR label** (no labels are used; the test split never is).
   All earlier image models started from natural-image weights and looked at 2D slices; with ~1,100 labels a 3D
   encoder cannot be learned from scratch with supervision, but the images themselves can teach it (two random
   augmentations of a tumour -> similar embeddings). More Duke images matter because every model so far is at chance
   on Duke. The MAMA-MIA challenge winner used 3D SimCLR on lesion-centred volumes. Evaluated with a linear probe
   against the **same architecture with random weights**, so any gain is due to the pretraining.
2. **Subtype-aware stacking**: level 1 = every image model's out-of-fold score (steps 11, 12, 13a; attach their
   notebook outputs), the step-9 kinetic score and the tumour volume from our cleaned mask; level 2 = a logistic
   regression on the clinical variables (age, menopause, race, HR, HER2) + volume + image scores, adding one input
   at a time, with subtype interactions and per-subtype models. This answers the main question of the project:
   **does the image add anything to the clinical data?**, on all ~1,100 train patients (OOF) and on val.

Kaggle setup: Accelerator **GPU T4 x2**, Internet **ON**.
""" + ATTACH_NEW + """
For the full stack also attach **+ Add Input -> Your Work -> Notebooks -> your step-11 and step-12 notebooks**
(their `stack_inputs.csv` are found automatically). Without them, step 13 stacks what it computes itself."""),
    params('''STEP = "step13"
PREFER = "v2"
RUN_SSL = True
SSL_EPOCHS = 150             # SimCLR epochs (stops earlier when SSL_MAX_MINUTES is reached)
SSL_BATCH = 64
SSL_MAX_MINUTES = 150
USE_UNLABELED = True         # also pretrain on the Duke patients without a pCR label (train / val splits only)
REPEATS = 5                  # repeated 5-fold CV for the linear probe and the level-2 models (DEBUG uses 2)
JOBS = 4
STACK_INPUTS = []            # extra folders / files with stack_inputs.csv (attached step 11 / 12 outputs are found anyway)
EXTRA_PIP = []
NEEDS_GPU = RUN_SSL          # 3D SimCLR needs the GPU (a DEBUG run may use the CPU)
TIME_BUDGET_H = 11.0
DEBUG = False                # True: 40 patients per split, 3 SimCLR epochs, 2 CV repeats
PUSH_RESULTS = False
NOTEBOOK_NAME = "step13"
'''),
    code(SETUP_NEW),
    code(HELPERS),
    code(CACHES_CELL),
    md("## 1. SimCLR pretraining of the 3D encoder, then the linear probe (GPU, ~45-60 min)"),
    code(r'''SSL = f"{OUT}/ssl3d"
if RUN_SSL:
    cmd = [sys.executable, "-m", "src.vitonly.ssl3d", "--out", SSL, "--epochs", str(3 if DEBUG else SSL_EPOCHS),
           "--batch", str(SSL_BATCH), "--max-minutes", str(SSL_MAX_MINUTES), "--repeats", str(2 if DEBUG else REPEATS),
           "--jobs", str(JOBS), "--prefer", PREFER, "--cache-root", "/kaggle/input", "/kaggle/working"]
    if not USE_UNLABELED: cmd.append("--no-unlabeled")
    if DEBUG: cmd += ["--limit", "40"]
    if DEBUG and not torch.cuda.is_available(): cmd.append("--cpu")      # quick check without a GPU
    say("1. SimCLR starts (a line every 5 epochs), then the linear probe")
    run_cmd(cmd)
    SRES = pd.read_csv(f"{SSL}/results.csv")
    hist = pd.read_csv(f"{SSL}/ssl_loss.csv")
    fig, ax = plt.subplots(figsize=(6, 3.2))
    ax.plot(hist.epoch + 1, hist.loss); ax.set_xlabel("epoch"); ax.set_ylabel("NT-Xent loss"); ax.set_title("SimCLR pretraining")
    plt.tight_layout(); plt.savefig(f"{OUT}/ssl_loss.png", dpi=120); plt.show()
    cols = ["set", "mode", "combat", "cv_auc", "oof_auc", "oof_within_subtype", "val_auc", "val_within_subtype",
            "oof_vs_lookup", "oof_vs_lookup_p"]
    print(SRES[[c for c in cols if c in SRES]].round(3).to_string(index=False))
    print(pd.read_csv(f"{SSL}/comparisons.csv")[["comparison", "oof_auc_a", "oof_auc_b", "oof_diff", "oof_p", "val_diff", "val_p"]]
          .round(3).to_string(index=False))
else:
    say("1. skipped (RUN_SSL = False)")
'''),
    md("## 2. Subtype-aware stacking: does the image add to the clinical data?"),
    code(r'''found = sorted(set(glob.glob("/kaggle/input/**/stack_inputs.csv", recursive=True)))   # attached step 11 / 12 outputs
inputs = found + list(STACK_INPUTS) + ([SSL] if RUN_SSL and os.path.exists(f"{SSL}/stack_inputs.csv") else [])
say("2. level-1 inputs: " + (", ".join(inputs) if inputs else "none attached (stacking uses clinical + volume + kinetic only)"))
ST = f"{OUT}/stacking"
cmd = [sys.executable, "-m", "src.vitonly.stacking", "--out", ST, "--repeats", str(2 if DEBUG else REPEATS),
       "--jobs", str(JOBS), "--prefer", PREFER, "--cache-root", "/kaggle/input", "/kaggle/working"]
if inputs: cmd += ["--inputs", *inputs]
if DEBUG: cmd += ["--limit", "40"]
run_cmd(cmd)
RES = pd.read_csv(f"{ST}/results.csv")
CMPS = pd.read_csv(f"{ST}/comparisons.csv")
VAL = pd.read_csv(f"{ST}/val_preds.csv", dtype={"pid": str})
say(f"2. done: {len(RES)} level-2 models")
'''),
    md("## 3. Summary"),
    code(r'''cols = ["model", "inputs", "cv_auc", "cv_auc_sd", "oof_auc", "oof_within_subtype", "oof_within_cohort", "val_auc",
        "val_ci_lo", "val_ci_hi", "val_within_subtype", "oof_vs_lookup", "oof_vs_lookup_p"]
print(RES[[c for c in cols if c in RES]].round(3).to_string(index=False))
r = RES.set_index("model")[["oof_auc", "val_auc"]]
ax = r.plot.barh(figsize=(8, 0.45 * len(r) + 1.5), width=0.8)
ax.set_xlim(0.45, max(0.8, float(np.nanmax(r.values)) + 0.02)); ax.legend(fontsize=8)
plt.tight_layout(); plt.savefig(f"{OUT}/stacking_auc.png", dpi=120); plt.show()
print("\nPaired comparisons (b - a):")
print(CMPS[["comparison", "oof_auc_a", "oof_auc_b", "oof_diff", "oof_p", "val_auc_a", "val_auc_b", "val_diff", "val_p"]]
      .round(3).to_string(index=False))
ok = RES[RES.model != "subtype_lookup"].sort_values("cv_auc", ascending=False)
BEST = {"clinical": "clinical", **{f"best stack {i + 1}: {m}": m for i, m in enumerate(ok.model.head(2)) if m != "clinical"}}
say("best level-2 models by CV: " + ", ".join(ok.model.head(3)))
''' + "\n" + COMPARE_TEAM),
    md("## 4. Results file"),
    code(r'''from src.vitonly.rcv import md_table
parts = []
if RUN_SSL and os.path.exists(f"{SSL}/RESULTS.md"):
    parts.append(open(f"{SSL}/RESULTS.md").read())
parts.append(open(f"{ST}/RESULTS.md").read())
parts.append("## Best models vs the team's models (val, paired DeLong vs the subtype lookup)\n\n" + md_table(CMP) + "\n")
open(f"{OUT}/RESULTS_step13.md", "w").write("\n".join(parts))
say(f"wrote {OUT}/RESULTS_step13.md -- download it from the Output tab (or PUSH_RESULTS)")
'''),
    code(PUSH.replace("if PUSH_RESULTS:", "if PUSH_RESULTS and not DEBUG:")),
]


# ------------------------------------------------------------- steps 14-15 (2026-11-18, after steps 11-13)
SETUP_1415 = (SETUP_NEW.replace('NEEDS = "src/vitonly/rcv.py"               # the steps 11-13 code (in the mnj-code-vaib zip made on 2026-11-04 or later)',
                                'NEEDS = "src/vitonly/trust.py"             # the steps 14-15 code (in the mnj-code-vaib zip made on 2026-11-18 or later)')
              .replace("steps 11-13", "steps 14-15").replace("2026-11-04", "2026-11-18"))
assert 'src/vitonly/trust.py' in SETUP_1415
ATTACH_1415 = (ATTACH_NEW.replace("steps 11-13", "steps 14-15").replace("2026-11-04", "2026-11-18")
               .replace("docs/03_methods/STEPS_11_13.md", "docs/03_methods/STEPS_14_15.md"))

NB14 = [
    md("""# Step 14: clinical-offset residual 3D CNN (GPU T4, ~1.5-2.5 h)
**The image network learns only what the clinical model cannot explain.**

What steps 9-13 showed: image-only models plateau at AUC ~0.60 (five different architectures), clinical + tumour size
reaches ~0.70, and the image adds a small, real increment on top (+0.016 OOF in step 13). Networks that were also asked
to predict subtype (auxiliary HR/HER2 heads, step 12) or were fed subtype (`mst_subtype`) did *worse*: they spent their
capacity re-learning what HR/HER2 already say. The best image signal, the SimCLR 3D encoder (step 13a), was only ever
used **frozen**. And every image model is at chance on Duke, a sign that it learns scanner / protocol appearance.

So here: `logit(pCR) = offset (clinical + size logistic regression, fixed) + f(3D tumour)`.
- `f` = the **step-13 SimCLR encoder, fine-tuned** (last 2 stages) + a **zero-initialised** head: training starts exactly
  at the clinical model, and the image can only move a patient when that lowers the loss (residual / offset learning).
- A **protocol-adversarial head** behind a gradient-reversal layer (DANN) pushes the embedding to forget the scanner
  protocol (batch = cohort x pixel size x slice thickness, as ComBat).
- **No leakage:** a training patient's offset is a cross-fitted prediction (never fitted on their own label); early
  stopping uses an inner 15% split; scoring is the same repeated 5-fold CV as steps 11-13 (OOF on ~1,100) + val.
- Output `stack_inputs.csv` (`s14_resid3d`, `s14_resid3d_comb`) feeds step 15.

Kaggle setup: Accelerator **GPU T4 x2**, Internet **ON**.
""" + ATTACH_1415 + """
**Also attach your step-13 notebook output** (+ Add Input -> Your Work -> Notebooks -> step 13): its
`ssl3d/encoder_ssl.pt` is found automatically. Without it, this notebook first runs SimCLR itself (~1.5 h more)."""),
    params('''STEP = "step14"
PREFER = "v2"
REPEATS = 2                  # repeated 5-fold CV (10 fine-tunings + 1 refit; DEBUG uses 1)
EPOCHS = 30                  # max epochs per fine-tuning (early stopping on an inner 15% split)
PATIENCE = 6
TRAIN_STAGES = 2             # encoder stages fine-tuned (0 = frozen encoder, 4 = all)
LR_ENC = 1e-4
LR_HEAD = 1e-3
ADV = 0.1                    # protocol-adversarial weight (0 = off)
SITE = False                 # True: the cohort joins the clinical offset (a site shortcut: report it separately)
SSL_WEIGHTS = ""             # "" = search /kaggle/input for encoder_ssl.pt (attach the step-13 output)
SSL_EPOCHS = 100             # only used when no step-13 encoder is attached
SSL_MAX_MINUTES = 90
EXTRA_PIP = []
NEEDS_GPU = True
TIME_BUDGET_H = 11.0
DEBUG = False                # True: 40 patients per split, 2 epochs, 1 CV repeat (a few minutes; CPU allowed)
PUSH_RESULTS = False
NOTEBOOK_NAME = "step14"
'''),
    code(SETUP_1415),
    code(HELPERS),
    code(CACHES_CELL),
    md("## 1. Fine-tune the residual network in every CV fold, then refit -> val"),
    code(r'''R14 = f"{OUT}/resid3d"
cmd = [sys.executable, "-m", "src.vitonly.resid3d", "--out", R14, "--repeats", str(1 if DEBUG else REPEATS),
       "--epochs", str(2 if DEBUG else EPOCHS), "--patience", str(PATIENCE), "--train-stages", str(TRAIN_STAGES),
       "--lr-enc", str(LR_ENC), "--lr-head", str(LR_HEAD), "--adv", str(ADV),
       "--ssl-epochs", str(1 if DEBUG else SSL_EPOCHS), "--ssl-max-minutes", str(SSL_MAX_MINUTES),
       "--prefer", PREFER, "--cache-root", "/kaggle/input", "/kaggle/working"]
if SSL_WEIGHTS: cmd += ["--ssl-weights", SSL_WEIGHTS]
if SITE: cmd.append("--site")
if DEBUG: cmd += ["--limit", "40"]
if DEBUG and not torch.cuda.is_available(): cmd += ["--cpu", "--workers", "0", "--batch", "16"]
say("1. residual fine-tuning starts (one line per fold)")
run_cmd(cmd)
RES = pd.read_csv(f"{R14}/results.csv")
CMPS = pd.read_csv(f"{R14}/comparisons.csv")
FOLDS = pd.read_csv(f"{R14}/folds.csv")
VAL = pd.read_csv(f"{R14}/val_preds.csv", dtype={"pid": str})
say("1. done")
'''),
    md("## 2. Summary: does the fine-tuned image residual add to the clinical model?"),
    code(r'''cols = ["model", "cv_auc", "cv_auc_sd", "oof_auc", "oof_within_subtype", "oof_within_cohort", "val_auc",
        "val_ci_lo", "val_ci_hi", "val_within_subtype", "val_duke", "val_ispy1", "val_ispy2"]
print(RES[[c for c in cols if c in RES]].round(3).to_string(index=False))
print("\nPaired comparisons (b - a):")
print(CMPS[["comparison", "oof_auc_a", "oof_auc_b", "oof_diff", "oof_ci_lo", "oof_ci_hi", "oof_p", "val_auc_a",
            "val_auc_b", "val_diff", "val_p"]].round(3).to_string(index=False))
print("\nPer fold:"); print(FOLDS.round(3).to_string(index=False))
LOG = pd.read_csv(f"{R14}/train_log.csv")
fig, ax = plt.subplots(1, 2, figsize=(12, 3.4))
for f, g in LOG.groupby("fold"):
    ax[0].plot(g.epoch, g.es_auc_comb, lw=0.8); ax[1].plot(g.epoch, g.es_auc_resid, lw=0.8)
ax[0].set(title="early-stopping split: offset + image AUC", xlabel="epoch"); ax[1].set(title="image residual alone", xlabel="epoch")
plt.tight_layout(); plt.savefig(f"{OUT}/curves.png", dpi=120); plt.show()
BEST = {"clinical offset": "clinical_offset", "offset + image (step 14)": "offset+image"}
''' + "\n" + COMPARE_TEAM),
    md("## 3. Results file"),
    code(r'''from src.vitonly.rcv import md_table
txt = open(f"{R14}/RESULTS.md").read()
txt += "\n## vs the team's models (val, paired DeLong vs the subtype lookup)\n\n" + md_table(CMP) + "\n"
open(f"{OUT}/RESULTS_step14.md", "w").write(txt)
say(f"wrote {OUT}/RESULTS_step14.md; resid3d/stack_inputs.csv is the hand-over: attach this notebook's output to step 15")
'''),
    code(PUSH.replace("if PUSH_RESULTS:", "if PUSH_RESULTS and not DEBUG:")),
]

NB15 = [
    md("""# Step 15: the final model + trust & explainability report (CPU or GPU, ~20-40 min)
**One calibrated, explainable model on clinical data + every image model's out-of-fold score, and the evidence
for when to trust it and when not.**

- **Model:** the same inputs as the step-13 stack (age, menopause, race, HR, HER2, tumour size, the kinetic score and
  the attached image scores), but three learners with different strengths, averaged (fixed in advance):
  L2 logistic regression (transparent baseline = step 13), an **Explainable Boosting Machine** (a glass-box GAM with
  pairwise interactions: every input's effect is an exact curve), and **monotone gradient boosting** (a higher image
  score can never lower the prediction). TabPFN v2 joins if it installs. The mean is then **Platt-calibrated** on OOF.
- **Trust report** (`TRUST_REPORT.md`), each on OOF (~1,100 patients) and val (177):
  1. discrimination with CIs, paired tests vs clinical-only and the subtype lookup;
  2. confusion matrices (TP / FP / TN / FN, sensitivity, specificity, PPV, NPV) at three operating points chosen on OOF:
     balanced (Youden), rule-out (sensitivity 90%), rule-in (specificity 90%);
  3. every subgroup (cohort, subtype, age, menopause, race): AUC with CI, calibration, confusion counts;
  4. fairness: equalized-odds gaps (the MAMA-MIA challenge metric);
  5. calibration slope / intercept per cohort and reliability plots;
  6. decision curve (net benefit vs treat-all / treat-none);
  7. uncertainty: conformal prediction sets (how often the model must say "uncertain"), risk-coverage, stability
     across CV repeats;
  8. explanations: coefficients with bootstrap CIs, permutation importance, EBM shape functions;
  9. leave-one-cohort-out (a site the model has not seen);
  10. plain-language verdicts: where the model is trustworthy, and where it is not, with the number behind each.

Kaggle setup: Accelerator **None** is enough (GPU T4 only speeds up TabPFN), Internet **ON** (pip installs).
""" + ATTACH_1415 + """
**Attach the outputs of your step 11, 12, 13 and 14 notebooks** (+ Add Input -> Your Work -> Notebooks): their
`stack_inputs.csv` are found automatically. The caches are optional here (they add the kinetic score and the mask
volume); without them the clinical variables + attached scores are used."""),
    params('''STEP = "step15"
PREFER = "v2"
SCORES = ["s13_ssl3d", "s14_resid3d", "s11_vit_all", "s12_attn_mil", "s12_mean", "s11_radiomics2_kin16"]   # ["all"] = every score found
LEARNERS = ["lr", "ebm", "gbm", "tabpfn"]   # unavailable ones are skipped and reported (TabPFN needs an HF_TOKEN secret)
SITE = True                  # also score a variant with the cohort as input (reported as a site shortcut, never the final model)
REPEATS = 5                  # repeated 5-fold CV (DEBUG uses 2)
JOBS = 4
STACK_INPUTS = []            # extra folders / files with stack_inputs.csv (attached notebook outputs are found anyway)
EXTRA_PIP = ["interpret-core", "statsmodels", "tabpfn"]
NEEDS_GPU = False
TIME_BUDGET_H = 11.0
DEBUG = False                # True: 40 patients per split, 2 CV repeats (a few minutes)
PUSH_RESULTS = False
NOTEBOOK_NAME = "step15"
'''),
    code(SETUP_1415),
    code(HELPERS),
    code(r'''# ==== which cache is used for each cohort (optional in step 15) ====
from src.vitonly.slabs import find_caches as vo_find_caches, cache_label
VO_CACHES = vo_find_caches(["/kaggle/input", "/kaggle/working"], PREFER)
say(f"caches found: {len(VO_CACHES)} cohorts" + ("" if VO_CACHES else " (fine: clinical variables + attached scores only)"))
for c in COH:
    print(f"  {c:6s}", f"{cache_label(VO_CACHES[c])}  {VO_CACHES[c]}" if c in VO_CACHES else "not attached", flush=True)
'''),
    md("## 1. Fit the learners, the calibrated ensemble and the full trust report"),
    code(r'''try:                                       # optional: TabPFN's weights are gated on Hugging Face
    from kaggle_secrets import UserSecretsClient
    os.environ["HF_TOKEN"] = UserSecretsClient().get_secret("HF_TOKEN")
    print("HF_TOKEN secret found: TabPFN can download its weights (if you accepted its licence on huggingface.co)")
except Exception:
    print("no HF_TOKEN secret: TabPFN is skipped unless its weights are cached (the other learners are enough)")
found = sorted(set(glob.glob("/kaggle/input/**/stack_inputs.csv", recursive=True)))
inputs = found + list(STACK_INPUTS)
say("1. level-1 inputs: " + (", ".join(inputs) if inputs else "NONE attached: the model uses clinical variables only "
    "(attach the step 11-14 notebook outputs for the image scores)"))
T15 = f"{OUT}/trust"
cmd = [sys.executable, "-m", "src.vitonly.trust", "--out", T15, "--repeats", str(2 if DEBUG else REPEATS),
       "--jobs", str(JOBS), "--prefer", PREFER, "--cache-root", "/kaggle/input", "/kaggle/working",
       "--scores", *SCORES, "--learners", *LEARNERS]
if inputs: cmd += ["--inputs", *inputs]
if SITE: cmd.append("--site")
if not VO_CACHES: cmd.append("--no-kinetic")
if DEBUG: cmd += ["--limit", "40"]
run_cmd(cmd)
RES = pd.read_csv(f"{T15}/results.csv")
CMPS = pd.read_csv(f"{T15}/comparisons.csv")
VAL = pd.read_csv(f"{T15}/val_preds.csv", dtype={"pid": str})
say("1. done")
'''),
    md("## 2. Discrimination and the paired comparisons"),
    code(r'''cols = ["model", "cv_auc", "oof_auc", "oof_ci_lo", "oof_ci_hi", "oof_within_subtype", "oof_within_cohort", "val_auc",
        "val_ci_lo", "val_ci_hi", "val_within_subtype"]
print(RES[[c for c in cols if c in RES]].round(3).to_string(index=False))
print("\nPaired comparisons (b - a):")
print(CMPS[["comparison", "oof_auc_a", "oof_auc_b", "oof_diff", "oof_ci_lo", "oof_ci_hi", "oof_p", "val_diff", "val_p"]]
      .round(3).to_string(index=False))
final = [m for m in RES.model if m.endswith("|ensemble") and "+site" not in m][-1]
BEST = {"final (calibrated)": "final_calibrated", "clinical ensemble": "clinical|ensemble", "final, uncalibrated": final}
''' + "\n" + COMPARE_TEAM),
    md("## 3. Trust: confusion matrices, subgroups, fairness, calibration, decision curve, uncertainty, site transfer"),
    code(r'''from IPython.display import Image, display
for f, title in [("confusion.csv", "Confusion matrices at the OOF-chosen operating points"),
                 ("subgroups.csv", "Subgroups (Youden threshold)"), ("equalized_odds.csv", "Fairness: equalized-odds gaps"),
                 ("calibration.csv", "Calibration by cohort"), ("decision_curve.csv", "Decision curve (OOF)"),
                 ("conformal.csv", "Conformal prediction sets (val)"), ("selective.csv", "Risk-coverage and stability (OOF)"),
                 ("loco.csv", "Leave-one-cohort-out")]:
    t = pd.read_csv(f"{T15}/{f}")
    print(f"\n=== {title} ===")
    print(t.round(3).to_string(index=False) if len(t) else "(empty)")
display(Image(f"{T15}/calibration_decision_curve.png"))
'''),
    md("## 4. Explanations"),
    code(r'''IMP = pd.read_csv(f"{T15}/importance.csv")
for m, g in IMP.groupby("method"):
    print(f"\n=== {m} ===")
    print(g.sort_values("value", key=abs, ascending=False).round(3).to_string(index=False))
if os.path.exists(f"{T15}/ebm_shapes.png"):
    display(Image(f"{T15}/ebm_shapes.png"))
'''),
    md("## 5. Report file"),
    code(r'''from src.vitonly.rcv import md_table
txt = open(f"{T15}/TRUST_REPORT.md").read()
txt += "\n## vs the team's models (val, paired DeLong vs the subtype lookup)\n\n" + md_table(CMP) + "\n"
open(f"{OUT}/RESULTS_step15.md", "w").write(txt)
print(txt[:6000])
say(f"wrote {OUT}/RESULTS_step15.md (the full trust report) -- download it from the Output tab (or PUSH_RESULTS)")
'''),
    code(PUSH.replace("if PUSH_RESULTS:", "if PUSH_RESULTS and not DEBUG:")),
]


# ------------------------------------------------------------- step 16 (2026-11-28): foundation-model benchmark
PREVIOUS_MODELS = r'''# ==== every earlier model, from the team's result files and docs (NOT re-run here; edit if a number changes) ====
# group, model, input, OOF AUC (train, repeated CV), val AUC, val CI low, val CI high, source
PREVIOUS = pd.DataFrame([
    ("clinical", "Subtype lookup (HR/HER2, 3 rows)", "clinical", 0.627, 0.662, 0.58, 0.74, "docs/04_results/results_log.md 2; step 11"),
    ("clinical", "B0 logistic regression", "clinical", np.nan, 0.639, 0.55, 0.73, "results/A/b0_lr_s0"),
    ("clinical", "B1 logistic regression", "clinical + box size", np.nan, 0.653, 0.57, 0.74, "results/A/b1_lr_s0"),
    ("clinical", "Clinical, 10 variables (step 13)", "clinical", 0.688, 0.649, np.nan, np.nan, "EXPLAIN_STEPS_9_TO_13 4b"),
    ("clinical", "Clinical + tumour volume (step 13)", "clinical + volume", 0.696, 0.656, np.nan, np.nan, "EXPLAIN_STEPS_9_TO_13 4b"),
    ("image only", "B3 MAE ViT fine-tuned (cache v2)", "image", np.nan, 0.559, 0.47, 0.65, "docs/04_results/results_log.md 4"),
    ("image only", "Supervised ImageNet ViT fine-tuned", "image", np.nan, 0.538, np.nan, np.nan, "docs/04_results/results_log.md 4a"),
    ("image only", "DINOv2 fine-tuned, early phase", "image", np.nan, 0.608, 0.52, 0.70, "docs/04_results/results_log.md 4b"),
    ("image only", "ResNet-18 fine-tuned, early phase", "image", np.nan, 0.626, 0.54, 0.72, "docs/04_results/results_log.md 4b (1-epoch spike)"),
    ("image only", "Fine-tuned DINOv2 (step 10)", "image", np.nan, 0.611, np.nan, np.nan, "STEPS_11_13 1"),
    ("image only", "Radiomics only (29 features)", "image features", np.nan, 0.631, 0.54, 0.72, "docs/04_results/results_log.md 8"),
    ("image only", "Frozen DINOv2, all slices (step 11 vit_all)", "image", 0.597, 0.547, np.nan, np.nan, "EXPLAIN_STEPS_9_TO_13 2"),
    ("image only", "Medical Slice Transformer (step 12, mst_noaux)", "image", 0.618, 0.580, np.nan, np.nan, "EXPLAIN_STEPS_9_TO_13 3"),
    ("image only", "SimCLR 3D CNN (step 13)", "image", 0.582, 0.577, np.nan, np.nan, "EXPLAIN_STEPS_9_TO_13 4a"),
    ("image + clinical", "F1 concat fusion (old v1 cache)", "image + clinical", np.nan, 0.678, 0.59, 0.76, "docs/04_results/results_log.md 3"),
    ("image + clinical", "F2 attention fusion (old v1 cache)", "image + clinical", np.nan, 0.690, 0.60, 0.77, "docs/04_results/results_log.md 3"),
    ("image + clinical", "Radiomics + subtype", "image features + subtype", np.nan, 0.700, 0.62, 0.78, "docs/04_results/results_log.md 8"),
    ("image + clinical", "kin16 + subtype + ComBat (step 9)", "image features + subtype", np.nan, 0.673, np.nan, np.nan, "STEPS_11_13 1"),
    ("image + clinical", "Frozen DINOv2 + subtype (step 11)", "image + subtype", 0.694, 0.630, np.nan, np.nan, "EXPLAIN_STEPS_9_TO_13 2"),
    ("image + clinical", "SimCLR 3D + subtype, ComBat (step 13)", "image + subtype", 0.691, 0.674, np.nan, np.nan, "EXPLAIN_STEPS_9_TO_13 4a"),
    ("image + clinical", "Stack: clinical + volume + SimCLR score (step 13)", "image + clinical", 0.712, 0.670, 0.58, 0.76, "EXPLAIN_STEPS_9_TO_13 4b"),
    ("image + clinical", "Residual 3D CNN (step 14)", "image + clinical", 0.712, 0.668, np.nan, np.nan, "STEPS_14_15 / thread notes"),
    ("image + clinical", "Final calibrated ensemble (step 15)", "image + clinical", np.nan, 0.655, np.nan, np.nan, "STEPS_14_15 / TRUST_REPORT"),
], columns=["group", "model", "input", "oof_auc", "val_auc", "val_ci_lo", "val_ci_hi", "source"])
PREVIOUS["run"] = "earlier step"
'''

NB16 = [
    md("""# Step 16: foundation-model benchmark (GPU T4, ~2-3 h)
**Question:** does pretraining on *medical* images give better, more site-robust MRI features for pCR than
pretraining on *natural photos*? Five very different methods (ViT, radiomics, SimCLR, slice transformer, 3D CNN)
all stop near 0.60 image-only and are at chance on Duke. Either the pre-treatment image holds little pCR signal, or
every encoder we used learned from the wrong kind of images. This notebook tells the two apart.

**Rule: only the encoder changes.** Same cache, same `sub` input (log pre / wash-in / wash-out), same tumour crop,
every tumour slice (up to 32) with an area-weighted mean, 32 whitened PCA components inside each fold (so a 2,048-d
ResNet cannot win by being wider than a 256-d MedSAM), the same L2 logistic regression and the same repeated nested
CV as steps 11-13. A frozen encoder + linear probe measures what the features already know.

| encoder | pretraining data | how it learned | what it tests |
|---|---|---|---|
| `random_vit` | none | none | the floor: does pretraining matter at all? |
| `vit_sup` | ImageNet photos | labels | natural images + labels |
| `mae` | ImageNet photos | masked-patch reconstruction | natural images, self-supervised (BreastDCEDL's init) |
| **`dinov2_b`** | 142M curated photos | self-distillation | best natural-image FM, our current encoder: **the reference** |
| `biomedclip` | 15M PubMed figure-caption pairs | image-text contrastive | medical domain, image-text |
| `radimagenet_r50` | 1.35M CT / MRI / ultrasound | radiology labels | radiology domain, supervised (ResNet-50: a CNN, note in the report) |
| `medsam_b` | ~1.6M medical image-mask pairs | segmentation | medical domain, boundary-focused |
| SimCLR 3D (step 13) | our own breast MRIs | contrastive, 3D | in-domain extreme (in the final table from step 13) |

What comes out, one analysis per sub-question:
- **H1 domain**: OOF / val AUC per encoder (image only and + subtype, ComBat off / on), paired vs DINOv2, Holm-corrected.
- **H2 site robustness**: how well the scanner protocol can be guessed from each encoder's features, before / after
  ComBat; leave-one-cohort-out AUC, raw and with label-free ComBat.
- **H3 added value**: clinical + volume, then + each encoder's image score (the step-13 ladder).
- **H4 data efficiency**: OOF AUC with 10 / 25 / 50 / 100% of the training labels.
- **Explanation maps** (CAM): which tumour regions push the prediction towards pCR, for the reference and the best
  medical encoder (exact for a linear probe on mean-pooled tokens; Grad-CAM gives the same map for such a head).
- **The final table** at the end: every encoder next to every earlier model of the project.

Kaggle setup: Accelerator **GPU T4 x2**, Internet **ON** (BiomedCLIP and MedSAM download from the Hugging Face hub).
""" + ATTACH_NEW.replace("steps 11-13", "step 16").replace("2026-11-04", "2026-11-28") + """
- optional, for `radimagenet_r50`: a private Dataset with the RadImageNet **PyTorch** ResNet-50 checkpoint (file name
  like `RadImageNet-ResNet50.pt`; official weights from the RadImageNet project, check the licence). Without it the
  encoder is skipped and the report says so.
- optional, to skip re-embedding after a timeout: attach this notebook's own earlier output (its
  `embeddings/slices_*_sub.npz` are reused when `REUSE_EMBEDDINGS = True`)."""),
    params('''STEP = "step16"
PREFER = "v2"                # cache format when several are attached: v2 = raw mnj-cache2-*, v1 = uint8
ENCODERS = ["random_vit", "vit_sup", "mae", "dinov2_b", "biomedclip", "radimagenet_r50", "medsam_b"]
                             # optional extras: "dinov2_s", "dinov2_l" (does model size matter?)
REFERENCE = "dinov2_b"       # every encoder is compared with this one
VIT_NORM = "sub"             # the same input for every encoder (step-11 best)
MAX_SLICES = 32
MODES = ["image", "+subtype"]
REPEATS = 5                  # repeated 5-fold CV (DEBUG uses 1)
FRACS = [0.1, 0.25, 0.5, 1.0]  # data efficiency: fraction of each training fold kept
RUN_LOCO = True              # leave-one-cohort-out per encoder
RUN_ADDED_VALUE = True       # clinical + volume + image score (needs the caches for the tumour volume; CPU, ~5 min)
RUN_CAM = True               # explanation maps for the reference + the best medical encoder (GPU, ~2 min)
CAM_PATIENTS = 6
REUSE_EMBEDDINGS = True      # reuse slices_<encoder>_sub.npz found under /kaggle/input (resume after a timeout)
JOBS = 4
EXTRA_PIP = ["open_clip_torch"]   # BiomedCLIP; MedSAM comes with transformers
NEEDS_GPU = True
TIME_BUDGET_H = 11.0
DEBUG = False                # True: 40 patients per split, 1 CV repeat, tiny-dinov2 only: minutes, checks the notebook
PUSH_RESULTS = False
NOTEBOOK_NAME = "step16"
'''),
    code(SETUP_NEW.replace('NEEDS = "src/vitonly/rcv.py"               # the steps 11-13 code (in the mnj-code-vaib zip made on 2026-11-04 or later)',
                           'NEEDS = "src/vitonly/fm_bench.py"          # the step-16 code (in the mnj-code-vaib zip made on 2026-11-28 or later)')
                  .replace("steps 11-13 code", "step-16 code")),
    code(HELPERS),
    code(CACHES_CELL),
    md("""## 1. Embeddings: every encoder on every tumour slice (GPU)
One subprocess per encoder, so a failed download (e.g. no RadImageNet weights) skips that encoder only. Each
`slices_<encoder>_sub.npz` is saved under `embeddings/`: make a Dataset from this notebook's output to reuse them.
Typical T4 times: ViT-B models ~10-20 min each, MedSAM (1024 px input) ~60-90 min."""),
    code(r'''EMB_DIR = f"{OUT}/embeddings"
os.makedirs(EMB_DIR, exist_ok=True)
RUN_ENCODERS = ["tiny-dinov2"] if DEBUG else list(ENCODERS)
SKIPPED = {}
for enc in RUN_ENCODERS:
    target = f"{EMB_DIR}/slices_{enc}_{VIT_NORM}.npz"
    old = sorted(glob.glob(f"/kaggle/input/**/slices_{enc}_{VIT_NORM}.npz", recursive=True)) if REUSE_EMBEDDINGS else []
    if old and not DEBUG:
        shutil.copy(old[0], target); say(f"1. {enc}: reused {old[0]}"); continue
    if budget_left() < 1.0:
        SKIPPED[enc] = "time budget"; say(f"1. {enc}: SKIPPED, less than 1 h of the time budget left"); continue
    cmd = [sys.executable, "-m", "src.vitonly.slice_embed", "--out", EMB_DIR, "--backbone", enc, "--norm", VIT_NORM,
           "--max-slices", str(MAX_SLICES), "--prefer", PREFER, "--cache-root", "/kaggle/input", "/kaggle/working"]
    if DEBUG: cmd += ["--limit", "40"]
    if DEBUG and not torch.cuda.is_available(): cmd.append("--cpu")
    say(f"1. {enc}: embedding starts")
    try:
        run_cmd(cmd)
    except subprocess.CalledProcessError:
        SKIPPED[enc] = "failed (weights / download / memory): see the log above"
        say(f"1. {enc}: FAILED -> skipped, the benchmark goes on without it")
if DEBUG:                                  # two stand-ins so the comparisons run in a debug check
    e = dict(np.load(f"{EMB_DIR}/slices_tiny-dinov2_{VIT_NORM}.npz", allow_pickle=True))
    rng = np.random.default_rng(0)
    for name in ("dinov2_b", "random_vit"):
        e2 = dict(e); e2["emb"] = (e["emb"].astype(np.float32) + rng.normal(0, .1, e["emb"].shape)).astype(np.float16)
        np.savez(f"{EMB_DIR}/slices_{name}_{VIT_NORM}.npz", **e2)
DONE = sorted(os.path.basename(f)[7:-len(VIT_NORM) - 5] for f in glob.glob(f"{EMB_DIR}/slices_*_{VIT_NORM}.npz"))
say(f"1. embeddings ready: {DONE} | skipped: {SKIPPED or 'none'}")
'''),
    md("""## 2. Benchmark: H1 domain, H2 site robustness, H3 added value, H4 data efficiency (CPU, ~20-40 min)
`src/vitonly/fm_bench.py`: the step-11 scorer (`rcv.py`) on each encoder's embeddings, then the site-leakage probe,
leave-one-cohort-out, the clinical ladder and the label-fraction curves."""),
    code(r'''SC = f"{OUT}/bench"
cmd = [sys.executable, "-m", "src.vitonly.fm_bench", "--embeddings", EMB_DIR, "--norm", VIT_NORM, "--out", SC,
       "--reference", REFERENCE, "--modes", *MODES, "--repeats", str(1 if DEBUG else REPEATS),
       "--fracs", *map(str, FRACS), "--jobs", str(JOBS), "--prefer", PREFER, "--cache-root", "/kaggle/input", "/kaggle/working",
       "--skipped", "; ".join(f"{k}: {v}" for k, v in SKIPPED.items())]
if not RUN_LOCO: cmd.append("--no-loco")
if not RUN_ADDED_VALUE: cmd.append("--no-added-value")
if DEBUG: cmd += ["--limit", "40"]
say("2. benchmark starts")
run_cmd(cmd)
RES = pd.read_csv(f"{SC}/results.csv"); RES["combat"] = RES.combat.astype(str).str.lower() == "true"
CMPS = pd.read_csv(f"{SC}/comparisons.csv")
SUMM = pd.read_csv(f"{SC}/summary_encoders.csv")
LEAK = pd.read_csv(f"{SC}/site_leakage.csv")
LOCO = pd.read_csv(f"{SC}/loco.csv") if os.path.getsize(f"{SC}/loco.csv") > 2 else pd.DataFrame()
EFF = pd.read_csv(f"{SC}/data_efficiency.csv")
ADD = pd.read_csv(f"{SC}/added_value.csv") if os.path.exists(f"{SC}/added_value.csv") else pd.DataFrame()
VAL = pd.read_csv(f"{SC}/val_preds.csv", dtype={"pid": str})
say(f"2. done: {len(SUMM)} encoders")
print(SUMM.round(3).to_string(index=False))
'''),
    md("## 3. Figures: AUC per encoder, site leakage, data efficiency, leave-one-cohort-out"),
    code(r'''COL = {"none": "#9a9a9a", "natural": "#3b75af", "medical": "#c8553d", "other": "#6a6a6a"}
lk = float(RES.loc[RES.set == "subtype_lookup", "oof_auc"].iloc[0])
s = SUMM.sort_values("oof_image")
fig, axes = plt.subplots(1, 3, figsize=(17, 0.5 * len(s) + 2.5))
ax = axes[0]
y = np.arange(len(s))
ax.barh(y, s.oof_image, color=[COL.get(f, "#666") for f in s.family], alpha=.9, label="OOF (train, low noise)")
ax.errorbar(s.val_image, y, xerr=[s.val_image - s.val_ci_lo, s.val_ci_hi - s.val_image], fmt="ko", ms=4, lw=1,
            label="val (95% CI)")
ax.axvline(0.5, color="#bbb", lw=1); ax.axvline(lk, color="k", ls="--", lw=1, label=f"subtype lookup {lk:.3f}")
ax.set_yticks(y, [f"{e} ({f})" for e, f in zip(s.encoder, s.family)])
ax.set_xlim(min(0.4, np.nanmin(s[["oof_image", "val_ci_lo"]].values) - .02), max(0.8, np.nanmax(s[["oof_image", "val_ci_hi"]].values) + .02))
ax.set_xlabel("AUC, image only"); ax.set_title("H1: AUC by encoder"); ax.legend(fontsize=7, loc="lower right")
ax = axes[1]
if len(LEAK):
    l = LEAK.set_index("encoder").reindex(s.encoder)
    ax.barh(y - .2, l["raw"], .4, label="raw", color="#888"); ax.barh(y + .2, l["combat"], .4, label="after ComBat", color="#2a9d8f")
    ax.axvline(float(l.chance.iloc[0]), color="k", ls="--", lw=1, label="chance")
    ax.set_yticks(y, s.encoder); ax.set_xlabel("balanced accuracy, guessing the scanner protocol")
    ax.set_title("H2a: scanner signal in the features\n(lower = more robust)"); ax.legend(fontsize=7)
ax = axes[2]
fam = SUMM.set_index("encoder").family
fr = [c for c in EFF.columns if c.endswith("%")]
for enc, r in EFF.set_index("encoder").iterrows():
    ax.plot([float(c[:-1]) for c in fr], r[fr].astype(float).values, "o-", color=COL.get(fam.get(enc, "other"), "#666"),
            label=enc)
ax.set_xscale("log"); ax.set_xticks([float(c[:-1]) for c in fr], [c for c in fr]); ax.minorticks_off()
ax.set_xlabel("% of training labels used"); ax.set_ylabel("OOF AUC"); ax.set_title("H4: data efficiency")
ax.legend(fontsize=7)
plt.tight_layout(); plt.savefig(f"{OUT}/fig_encoders.png", dpi=130); plt.show()
if len(LOCO):
    piv = LOCO.pivot_table(index="encoder", columns=["held_out", "variant"], values="auc").reindex(s.encoder[::-1])
    fig, ax = plt.subplots(figsize=(1.2 * piv.shape[1] + 3, 0.45 * len(piv) + 1.5))
    im = ax.imshow(piv.values, cmap="RdBu_r", vmin=0.35, vmax=0.75)
    ax.set_xticks(range(piv.shape[1]), [f"{a}\n{b}" for a, b in piv.columns], fontsize=8); ax.set_yticks(range(len(piv)), piv.index)
    for i in range(piv.shape[0]):
        for j in range(piv.shape[1]):
            ax.text(j, i, f"{piv.values[i, j]:.2f}", ha="center", va="center", fontsize=8)
    ax.set_title("H2b: leave-one-cohort-out AUC (trained without that cohort)"); plt.colorbar(im, ax=ax, shrink=.8)
    plt.tight_layout(); plt.savefig(f"{OUT}/fig_loco.png", dpi=130); plt.show()
print("Paired comparisons (b - a; Holm-corrected p over the encoders):")
print(CMPS[["question", "comparison", "oof_auc_a", "oof_auc_b", "oof_diff", "oof_p", "oof_p_holm", "val_diff", "val_p"]]
      .round(3).to_string(index=False))
'''),
    md("""## 4. Explanation maps (CAM): where does each encoder see pCR?
The probe is linear and the patient vector is a (weighted) mean of patch tokens, so every patch's share of the
pCR logit is exactly `w . token` (`fm_bench.linear_map`): a class activation map. Red = pushes towards pCR, blue =
towards residual disease. Shown on the early post-contrast channel of the largest tumour slice, for the val patients
the reference model is most sure about. Use these as a sanity check (does the map sit on the tumour and its rim, or
on the background / crop border?), not as proof of biology."""),
    code(r'''if RUN_CAM and not DEBUG:
    from src.vitonly import fm_zoo
    from src.vitonly.fm_bench import cam_maps
    from src.vitonly.slabs import load_slab, raw
    from src.vitonly.norms import make_views
    from src.vitonly.roi import roi_area_per_slice
    from src.data.transforms import eval_transform
    MAPS = np.load(f"{SC}/linear_maps.npz")
    med = SUMM[SUMM.family == "medical"].encoder.tolist()
    show_enc = [REFERENCE] + med[:1]
    col = f"{REFERENCE}|image|raw"
    v = VAL.dropna(subset=[col]).sort_values(col)
    pts = pd.concat([v.tail(CAM_PATIENTS // 2), v.head(CAM_PATIENTS - CAM_PATIENTS // 2)])
    from src.vitonly.radiomics2 import load_table
    TAB, CACH, _ = load_table(["/kaggle/input", "/kaggle/working"], PREFER, COH)
    TAB = TAB.set_index(TAB.pid.astype(str))
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    fig, axes = plt.subplots(len(show_enc) + 1, len(pts), figsize=(2.6 * len(pts), 2.7 * (len(show_enc) + 1)), squeeze=False)
    imgs = {}
    for j, r in enumerate(pts.itertuples()):
        t = TAB.loc[r.pid]; slab = load_slab(f"{CACH[t.cohort]}/{r.pid}.npz")
        idx = np.arange(slab["t0"], max(slab["t1"], slab["t0"] + 1))
        k = idx[[int(np.argmax(roi_area_per_slice(slab, idx)))]]
        imgs[r.pid] = make_views(slab, k, VIT_NORM, "tumor", float(t.xy_spacing), zoom=1.6, x_raw=raw(slab, k))   # (1, 3, 240, 240)
        axes[0][j].imshow(imgs[r.pid][0, 1, 8:-8, 8:-8].numpy(), cmap="gray")
        axes[0][j].set_title(f"{r.pid} | pCR={int(r.label)} | p={pts.loc[pts.pid == r.pid, col].iloc[0]:.2f}", fontsize=8)
    for i, enc in enumerate(show_enc, start=1):
        try:
            m = fm_zoo.make(enc).to(dev)
        except Exception as e:
            say(f"4. CAM {enc}: cannot load ({e})"); continue
        w = MAPS[f"{enc}__w"]
        for j, r in enumerate(pts.itertuples()):
            x = eval_transform(imgs[r.pid].to(dev).unsqueeze(0), m.mean, m.std)[0]
            c = cam_maps(m, x, w)[0]
            c = torch.nn.functional.interpolate(torch.tensor(c)[None, None], size=(224, 224), mode="bilinear")[0, 0].numpy()
            lim = np.abs(c).max() + 1e-9
            axes[i][j].imshow(imgs[r.pid][0, 1, 8:-8, 8:-8].numpy(), cmap="gray")
            axes[i][j].imshow(c, cmap="RdBu_r", vmin=-lim, vmax=lim, alpha=.45)
        axes[i][0].set_ylabel(enc, fontsize=9)
        del m; torch.cuda.empty_cache()
    for a in axes.ravel(): a.set_xticks([]); a.set_yticks([])
    plt.suptitle("Patch contribution to the pCR logit (red = towards pCR)", fontsize=10)
    plt.tight_layout(); plt.savefig(f"{OUT}/fig_cam.png", dpi=130); plt.show()
else:
    say("4. explanation maps skipped (RUN_CAM = False or DEBUG)")
'''),
    md("## 5. Val: the encoders against the team's models (paired DeLong vs the subtype lookup)"),
    code(r'''BEST = {}
for e in SUMM.encoder:
    BEST[f"{e} (image)"] = f"{e}|image|raw"
    if f"clinical + volume + {e}" in VAL: BEST[f"clinical + volume + {e}"] = f"clinical + volume + {e}"
if "clinical + volume" in VAL: BEST["clinical + volume"] = "clinical + volume"
''' + COMPARE_TEAM),
    md("""## 6. The final table: every model of the project, side by side
Earlier models come from their saved results (listed with the source; not re-run here). The new rows come from this
run. **Read OOF first** (all ~1,100 train patients); val has a 95% CI of about +-0.08, so val differences under ~0.08
between two rows are not evidence. The test set is still untouched."""),
    code(PREVIOUS_MODELS + r'''
new = []
for r in SUMM.itertuples():
    new.append(("image only", f"{r.encoder} frozen + probe ({r.family})", "image", r.oof_image, r.val_image,
                r.val_ci_lo, r.val_ci_hi, "this run (step 16)"))
    row = SUMM.set_index("encoder").loc[r.encoder]
    new.append(("image + clinical", f"{r.encoder} + subtype", "image + subtype", row["oof_+subtype"],
                row["val_+subtype"], np.nan, np.nan, "this run (step 16)"))
for _, r in ADD.iterrows():
    img = isinstance(r.encoder, str) and r.encoder != ""
    new.append(("image + clinical" if img else "clinical", r.model, "clinical + volume" + (" + image" if img else ""),
                r.oof_auc, r.val_auc, r.val_ci_lo, r.val_ci_hi, "this run (step 16)"))
NEW = pd.DataFrame(new, columns=["group", "model", "input", "oof_auc", "val_auc", "val_ci_lo", "val_ci_hi", "source"])
NEW["run"] = "step 16"
ALL = pd.concat([PREVIOUS, NEW], ignore_index=True)
ALL["group"] = pd.Categorical(ALL.group, ["clinical", "image only", "image + clinical"], ordered=True)
ALL = ALL.sort_values(["group", "oof_auc", "val_auc"], ascending=[True, False, False], na_position="last")
ALL.to_csv(f"{OUT}/SUMMARY_ALL_MODELS.csv", index=False)
print(ALL.drop(columns=["source"]).round(3).to_string(index=False))

# the summary board: one picture with every model (val AUC with CI where known; OOF as a diamond)
A = ALL.reset_index(drop=True)
fig, ax = plt.subplots(figsize=(10, 0.27 * len(A) + 1.5))
yy = np.arange(len(A))[::-1]
gc = {"clinical": "#6c757d", "image only": "#3b75af", "image + clinical": "#2a9d8f"}
for y_, r in zip(yy, A.itertuples()):
    c = gc[str(r.group)]
    if r.val_ci_lo == r.val_ci_lo:
        ax.plot([r.val_ci_lo, r.val_ci_hi], [y_, y_], color=c, lw=1.5, alpha=.6)
    ax.plot(r.val_auc, y_, "o", color=c, mec="k" if r.run == "step 16" else c, mew=1.2, ms=6)
    if r.oof_auc == r.oof_auc:
        ax.plot(r.oof_auc, y_, "D", color="white", mec=c, mew=1.5, ms=5)
ax.axvline(0.662, color="k", ls="--", lw=1); ax.text(0.663, yy[0] + .6, "subtype lookup (val)", fontsize=7)
ax.axvline(0.5, color="#ccc", lw=1)
ax.set_yticks(yy, [("* " if r.run == "step 16" else "") + r.model for r in A.itertuples()], fontsize=7)
ax.set_xlim(min(0.45, np.nanmin(A[["val_auc", "oof_auc"]].values) - .02), max(0.82, np.nanmax(A[["val_auc", "oof_auc"]].values) + .02))
ax.set_xlabel("AUC   (dot = val with 95% CI, diamond = OOF on train;  * = new in step 16)")
ax.set_title("All models so far, grouped: clinical | image only | image + clinical")
plt.tight_layout(); plt.savefig(f"{OUT}/fig_summary_all_models.png", dpi=140); plt.show()
'''),
    md("## 7. Results file\n`RESULTS_step16.md` = the benchmark report + the val comparison + the final table of every model."),
    code(r'''from src.vitonly.rcv import md_table
txt = open(f"{SC}/RESULTS.md").read()
txt += "\n## Encoders vs the team's models (val, paired DeLong vs the subtype lookup)\n\n" + md_table(CMP) + "\n"
txt += "\n## Every model of the project (earlier rows from their saved results, not re-run)\n\n" + md_table(ALL) + "\n"
open(f"{OUT}/RESULTS_step16.md", "w").write(txt)
say(f"wrote {OUT}/RESULTS_step16.md, SUMMARY_ALL_MODELS.csv and the figures -- download them from the Output tab (or PUSH_RESULTS)")
'''),
    code(PUSH.replace("if PUSH_RESULTS:", "if PUSH_RESULTS and not DEBUG:")),
]


# ------------------------------------------------------------- steps 17-18 (2026-12-01): explain/fairness, robustness/uncertainty
_OLD_NEEDS = 'NEEDS = "src/vitonly/rcv.py"               # the steps 11-13 code (in the mnj-code-vaib zip made on 2026-11-04 or later)'
SETUP_1718 = (SETUP_NEW.replace(_OLD_NEEDS, 'NEEDS = "src/vitonly/robust18.py"          # the steps 17-18 code (in the mnj-code-vaib zip made on 2026-12-01 or later)')
              .replace("steps 11-13 code", "steps 17-18 code"))
assert "robust18.py" in SETUP_1718
ATTACH_1718 = (ATTACH_NEW.replace("steps 11-13", "steps 17-18").replace("2026-11-04", "2026-12-01")
               .replace("docs/03_methods/STEPS_11_13.md", "docs/03_methods/STEPS_17_18.md"))

CACHES_OPTIONAL = r'''# ==== which cache is used for each cohort (optional here: only the image analyses and the kinetic score need them) ====
from src.vitonly.slabs import find_caches as vo_find_caches, cache_label
VO_CACHES = vo_find_caches(["/kaggle/input", "/kaggle/working"], PREFER)
say(f"caches found: {len(VO_CACHES)} cohorts" + ("" if VO_CACHES else " (fine: the tabular analyses still run; the image analyses are skipped)"))
for c in COH:
    print(f"  {c:6s}", f"{cache_label(VO_CACHES[c])}  {VO_CACHES[c]}" if c in VO_CACHES else "not attached", flush=True)
'''

FIND_INPUTS_1718 = r'''# ==== the earlier steps' outputs: every folder with oof_preds.csv / val_preds.csv / stack_inputs.csv ====
OOF_DIRS = sorted({os.path.dirname(p) for pat in ("oof_preds.csv", "stack_inputs.csv")
                   for p in glob.glob(f"/kaggle/input/**/{pat}", recursive=True)} | set(EXTRA_INPUTS))
say(f"{len(OOF_DIRS)} output folders of earlier steps found:")
for p in OOF_DIRS: print("  ", p)
if not OOF_DIRS:
    print("  NONE: attach the outputs of steps 11-15 (+ Add Input -> Your Work -> Notebooks). Without them only a model "
          "re-fitted here (clinical variables + the kinetic score) is analysed, and the 'all models' tables have 2-3 rows.")
'''

SHOW_HELPER_1718 = r'''from IPython.display import Image, display
def show(folder, f, title, cols=None, n=80):
    p = f"{folder}/{f}"
    if not os.path.exists(p):
        print(f"\n=== {title}: (not produced)"); return None
    try:
        t = pd.read_csv(p)
    except pd.errors.EmptyDataError:
        print(f"\n=== {title}: (empty: this analysis was skipped, e.g. no caches / encoder attached)"); return None
    print(f"\n=== {title} ===")
    if cols: t = t[[c for c in cols if c in t]]
    print(t.round(3).head(n).to_string(index=False) if len(t) else "(empty)")
    return t
def show_img(folder, f):
    if os.path.exists(f"{folder}/{f}"): display(Image(f"{folder}/{f}"))
'''

NB17 = [
    md("""# Step 17: how well, how fairly and how explainably does each model work? (CPU, ~15-30 min; GPU only speeds up the image part)
**This notebook answers the professor's questions about the models we built in steps 9-16, with numbers.** It does not
train a new, bigger model: it audits the existing ones (their out-of-fold and val predictions are already on disk) and
refits only small, transparent models where an analysis needs one.

| the professor asked | what this notebook does | file |
|---|---|---|
| *sensitivity, specificity and other measures for all the models* | every model (best 3 per step + the final model + clinical + subtype lookup): AUC, AUPRC, Brier, ECE; sensitivity, specificity, PPV, NPV, balanced accuracy, F1, MCC, likelihood ratios at three operating points chosen on OOF (balanced / rule-out sens 90% / rule-in spec 90%), Wilson CIs | `zoo_summary.csv`, `zoo_metrics.csv` |
| *statistical point of view* | paired bootstrap vs the lookup and the final model, **Holm-corrected** for testing many models; a **power table** (what AUC gap can 177 val patients detect? how many patients would +0.02 need?) | `zoo_vs_ref.csv`, `power.csv` |
| *does it work equitably across patient groups? how fair is the model? demographic / ethical differences* | per group (cohort, subtype, age, menopause, race): AUC, calibration, flag rate (demographic parity), TPR / FPR (equalized odds), PPV; **gaps with bootstrap CIs against the largest group**; **calibration tests** (does a predicted 30% mean 30% in every group?); who is in the data; **does removing age / menopause / race make the model fairer?** | `fairness_*.csv`, `calibration_test.csv`, `representation.csv`, `blind_vs_aware.csv` |
| *explainability is important* | what each kind of input is worth (drop-group ablation, paired); is every effect in the clinically expected direction?; **why this patient** (exact contributions); | `grouped_importance.csv`, `plausibility.csv`, `patient_explanations.csv`, `patient_cards.png` |
| *is the model predicting for the right person?* | who is flagged and who is missed (TP / FP / FN / TN profile); for the image model, **occlusion**: does its score change when the tumour is erased more than when the surroundings are? which MRI phase does it use? | `error_profile.csv`, `occlusion_*.csv`, `occlusion_map.png` |

Kaggle setup: Accelerator **None** is enough (GPU T4 only speeds the occlusion), Internet **ON**.
""" + ATTACH_1718 + """
**Attach the outputs of your step 11, 12, 13, 14, 15 (and 16) notebooks** (+ Add Input -> Your Work -> Notebooks):
their `oof_preds.csv` / `val_preds.csv` / `stack_inputs.csv` are found automatically. For the image occlusion also
the **step-13 output** (it holds `encoder_ssl.pt`) and the caches."""),
    params('''STEP = "step17"
PREFER = "v2"
ZOO_TOP = 3                  # best columns per earlier step shown in the "all models" tables
LEARNERS = ["lr", "gbm"]     # the small models refitted for the ablations (unavailable ones are skipped)
REPEATS = 2                  # repeated 5-fold CV for the refitted models (DEBUG uses 1)
RUN_IMAGE = True             # occlusion analysis of the 3D image encoder (needs the caches + the step-13 output)
OCCLUSION_N = 60             # val patients explained by occlusion (33 forward passes each)
JOBS = 4
EXTRA_INPUTS = []            # extra folders with oof_preds.csv / stack_inputs.csv (attached outputs are found anyway)
EXTRA_PIP = ["statsmodels"]
NEEDS_GPU = False
TIME_BUDGET_H = 11.0
DEBUG = False                # True: 40 patients per split, 1 CV repeat (a few minutes)
PUSH_RESULTS = False
NOTEBOOK_NAME = "step17"
'''),
    code(SETUP_1718),
    code(HELPERS),
    code(CACHES_OPTIONAL),
    md("## 1. Find the earlier steps' outputs and run the audit"),
    code(FIND_INPUTS_1718 + r'''
S17 = f"{OUT}/explain"
cmd = [sys.executable, "-m", "src.vitonly.explain17", "--out", S17, "--zoo-top", str(ZOO_TOP), "--learners", *LEARNERS,
       "--repeats", str(1 if DEBUG else REPEATS), "--jobs", str(JOBS), "--prefer", PREFER,
       "--cache-root", "/kaggle/input", "/kaggle/working", "--occlusion-n", str(6 if DEBUG else OCCLUSION_N)]
if OOF_DIRS: cmd += ["--inputs", *OOF_DIRS]
if not RUN_IMAGE: cmd.append("--no-image")
if DEBUG: cmd += ["--limit", "40"]
if DEBUG and not torch.cuda.is_available(): cmd += ["--cpu", "--workers", "0"]
say("1. the audit starts (prints a [explain17 ...] line per step)")
run_cmd(cmd)
say("1. done")
'''),
    md("## 2. Every model: sensitivity, specificity and the other measures; is a difference real?"),
    code(SHOW_HELPER_1718 + r'''
SUMM = show(S17, "zoo_summary.csv", "Every model (val unless stated; the Youden threshold was chosen on OOF)")
show(S17, "zoo_metrics.csv", "Three operating points per model (sensitivity, specificity, PPV, NPV, F1, MCC, LR+/-)",
     ["model", "set", "operating_point", "threshold", "sensitivity", "specificity", "PPV", "NPV", "balanced_accuracy", "F1", "MCC",
      "LR_plus", "LR_minus", "flagged_pct", "sens_ci_lo", "sens_ci_hi", "spec_ci_lo", "spec_ci_hi"], n=60)
show(S17, "zoo_vs_ref.csv", "Paired AUC differences vs the lookup / final model (Holm-corrected p)")
show(S17, "power.csv", "What can the data detect? (power)")
'''),
    md("## 3. Fairness: does it work equitably across patient groups?"),
    code(r'''REP = show(S17, "representation.csv", "Who is in the data (all cohorts)")
show(S17, "fairness_groups.csv", "Per group: AUC, calibration, flag rate, TPR, FPR, PPV", n=120)
show(S17, "fairness_gaps.csv", "Gaps against the largest group with 95% CIs (DISPARITY = CI excludes 0 and the gap is large)", n=120)
show(S17, "calibration_test.csv", "Does the score mean the same thing in every group? (p-values)")
show(S17, "blind_vs_aware.csv", "Does removing age / menopause / race make the model fairer?")
'''),
    md("## 4. Explainability: what does it rely on, is it plausible, why this patient, who is flagged?"),
    code(r'''show(S17, "grouped_importance.csv", "What each kind of input is worth (AUC drop when removed, paired)")
show(S17, "plausibility.csv", "Does every effect point the way clinical knowledge says?")
show(S17, "patient_explanations.csv", "Why did it say that for these patients?", n=20)
show(S17, "error_profile.csv", "Who is flagged and who is missed?")
show_img(S17, "patient_cards.png")
show(S17, "occlusion_channels.csv", "Image model: which MRI phase does it use?")
show(S17, "occlusion_patients.csv", "Image model: does it look at the tumour? (per patient)", n=10)
show_img(S17, "occlusion_map.png")
'''),
    md("## 5. Report file"),
    code(r'''txt = open(f"{S17}/EXPLAIN_FAIRNESS_REPORT.md", encoding="utf-8").read()
open(f"{OUT}/RESULTS_step17.md", "w", encoding="utf-8").write(txt)
print(txt[:5000])
say(f"wrote {OUT}/RESULTS_step17.md (the full report; the first lines are the plain-language verdicts)")
'''),
    code(PUSH.replace("if PUSH_RESULTS:", "if PUSH_RESULTS and not DEBUG:")),
]

NB18 = [
    md("""# Step 18: is it robust, what happens out of distribution, why is it uncertain, and when do we hold back? (CPU ~20-40 min; GPU T4 makes the image part ~3 min)
**This notebook answers the second half of the professor's list.** The model analysed is the step-15 kind (clinical +
tumour size + the image models' out-of-fold scores), bagged (every patient gets a spread of predictions from 20+
resampled models, which is the model's own disagreement) and Platt-calibrated.

| the professor asked | what this notebook does | file |
|---|---|---|
| *is it robust under perturbation? can it withstand noise?* | held-out patients' inputs are perturbed and re-scored (the model is **not** retrained): age error, tumour-size error, HR / HER2 misclassification (5-20%), image-score noise, missing image scores, missing demographics, a realistic mix. **Image perturbations** on the frozen 3D encoder: noise, gain, gamma, blur, coil bias field, phase misregistration, missing slices, half resolution, off-centre crop, missing late phase, a combined scanner shift. AUC change with paired CI, % of patients whose call flips, rank correlation | `perturbation_tabular.csv`, `perturbation_image.csv` |
| *does it remain reliable under real-world variation? the OOD problem* | **leave-one-cohort-out** (an unseen site) with calibration and a quick local recalibration; **can we detect** the new site (Mahalanobis distance AUC)? does distance predict error? how recognisable is each cohort (domain classifier)? | `loco.csv`, `ood_detection.csv`, `ood_vs_error.csv`, `domain_shift.csv` |
| *why might a model be uncertain? data vulnerability and model vulnerability* | uncertainty split into **aleatoric (data)** and **epistemic (model)** with the BALD decomposition, per group; which patients are model-uncertain (regression on size, unusual inputs, missing data, cohort, subtype); a **learning curve** (does more data shrink the model part?) | `uncertainty_groups.csv`, `uncertainty_drivers.csv`, `learning_curve.csv`, `uncertainty_vs_error.csv` |
| *cohort-dependency uncertainty* | AUC per cohort and a **random-effects meta-analysis**: between-cohort variance tau^2, I^2, and the prediction interval for a NEW site | `cohort_heterogeneity.csv` |
| *threshold? how to treat? how far is it considerable?* | sensitivity / specificity / PPV / NPV / net benefit across thresholds; **cost-weighted thresholds** (a missed responder costs r times a false alarm); a **three-zone policy** (unlikely / uncertain-defer / likely) with the observed pCR rate and CI per zone and cohort; **coverage curve** (how much deferral pays); a **safe operating envelope** (in-distribution, complete inputs, low model disagreement) with performance inside vs outside | `thresholds.csv`, `cost_thresholds.csv`, `zones.csv`, `coverage_curve.csv`, `envelope.csv`, `policy.png` |

Kaggle setup: Accelerator **GPU T4 x2** recommended (only the image perturbations use it; they also run on the CPU,
slowly), Internet **ON**.
""" + ATTACH_1718 + """
**Attach the outputs of your step 11-14 notebooks** (their `stack_inputs.csv` give the image scores) and the **step-13
output** (it holds `encoder_ssl.pt`, needed for the image perturbations)."""),
    params('''STEP = "step18"
PREFER = "v2"
LEARNERS = ["lr", "gbm"]
DRAWS = 5                    # random draws per tabular perturbation (DEBUG uses 2)
BAG_OOF = 10                 # bootstrap models per learner and CV fold (members = BAG x learners)
BAG_VAL = 30
REPEATS = 2                  # repeats for the kinetic level-1 score (DEBUG uses 1)
RUN_IMAGE = True             # image perturbations + image OOD (needs the caches and the step-13 output)
IMAGE_N = 400                # patients used for the image perturbations (all val + a train sample)
JOBS = 4
EXTRA_INPUTS = []
EXTRA_PIP = ["statsmodels"]
NEEDS_GPU = False
TIME_BUDGET_H = 11.0
DEBUG = False                # True: 40 patients per split, small bags (a few minutes)
PUSH_RESULTS = False
NOTEBOOK_NAME = "step18"
'''),
    code(SETUP_1718),
    code(HELPERS),
    code(CACHES_OPTIONAL),
    md("## 1. Bagged calibrated model, perturbations, OOD, uncertainty and the decision policy"),
    code(FIND_INPUTS_1718 + r'''
S18 = f"{OUT}/robust"
cmd = [sys.executable, "-m", "src.vitonly.robust18", "--out", S18, "--learners", *LEARNERS,
       "--draws", str(2 if DEBUG else DRAWS), "--bag-oof", str(3 if DEBUG else BAG_OOF), "--bag-val", str(6 if DEBUG else BAG_VAL),
       "--repeats", str(1 if DEBUG else REPEATS), "--jobs", str(JOBS), "--image-n", str(24 if DEBUG else IMAGE_N),
       "--prefer", PREFER, "--cache-root", "/kaggle/input", "/kaggle/working"]
if OOF_DIRS: cmd += ["--inputs", *OOF_DIRS]
if not RUN_IMAGE: cmd.append("--no-image")
if DEBUG: cmd += ["--limit", "40"]
if DEBUG and not torch.cuda.is_available(): cmd += ["--cpu", "--workers", "0"]
say("1. starts (prints a [robust18 ...] line per step)")
run_cmd(cmd)
say("1. done")
'''),
    md("## 2. Robustness: noise, input errors, image perturbations"),
    code(SHOW_HELPER_1718 + r'''
show(S18, "perturbation_tabular.csv", "Tabular perturbations: AUC change, paired CI, % calls flipped (OOF = ~1,100 patients)",
     ["set", "family", "perturbation", "auc_clean", "auc_perturbed", "auc_change", "paired_ci_lo", "paired_ci_hi", "paired_p",
      "class_flips_pct", "rank_correlation_with_clean"], n=60)
show_img(S18, "perturbation_tabular.png")
show(S18, "perturbation_image.csv", "Image perturbations (frozen 3D encoder + probe)",
     ["family", "perturbation", "n_patients", "auc_clean", "auc_perturbed", "auc_change", "paired_ci_lo", "paired_ci_hi", "paired_p",
      "class_flips_pct", "rank_correlation_with_clean"])
'''),
    md("## 3. Out of distribution: an unseen site, can we tell, does it hurt?"),
    code(r'''show(S18, "loco.csv", "Leave-one-cohort-out (+ local recalibration)")
show(S18, "ood_detection.csv", "Can a distance score tell the new site apart? (AUC; 0.5 = no)")
show(S18, "ood_vs_error.csv", "Does distance from the training data predict errors?")
show(S18, "domain_shift.csv", "How recognisable is each cohort? (site-shortcut risk)")
'''),
    md("## 4. Why is it uncertain? Data vs model; cohort dependency"),
    code(r'''show(S18, "uncertainty_groups.csv", "Aleatoric (data) vs epistemic (model) uncertainty, bits", n=60)
show(S18, "uncertainty_drivers.csv", "Which patients are model-uncertain?")
show(S18, "learning_curve.csv", "Does more training data help? (model vulnerability)")
show(S18, "uncertainty_vs_error.csv", "Does uncertainty flag errors?")
show(S18, "cohort_heterogeneity.csv", "AUC per cohort and random-effects heterogeneity")
'''),
    md("## 5. Thresholds, the decision policy, how far to defer, the safe envelope"),
    code(r'''show(S18, "thresholds.csv", "Operating characteristics across thresholds", n=40)
show(S18, "cost_thresholds.csv", "Cost-weighted thresholds (missed responder costs r x a false alarm)")
show(S18, "zones.csv", "Three-zone policy: observed pCR rate per zone", n=60)
show(S18, "coverage_curve.csv", "How far to defer: performance when answering only the most certain patients")
show(S18, "envelope.csv", "Inside vs outside the safe operating envelope", n=40)
show_img(S18, "policy.png")
'''),
    md("## 6. Report file"),
    code(r'''txt = open(f"{S18}/ROBUSTNESS_UNCERTAINTY_REPORT.md", encoding="utf-8").read()
open(f"{OUT}/RESULTS_step18.md", "w", encoding="utf-8").write(txt)
print(txt[:5000])
say(f"wrote {OUT}/RESULTS_step18.md (the full report; the first lines are the plain-language verdicts)")
'''),
    code(PUSH.replace("if PUSH_RESULTS:", "if PUSH_RESULTS and not DEBUG:")),
]


def step1_for(cohort, letter, size):
    """step1 with COHORT fixed: one notebook per cohort, so each keeps its own output (Kaggle makes a Dataset
    from a notebook's latest version only; re-running one notebook with another COHORT would replace it)."""
    cells = [dict(c) for c in NB_STEP1]
    cells[0] = md(f"""# Step 1{letter}: download the FULL {cohort.upper()} cohort ({size}) -> Dataset `mnj-raw-{cohort}`
This is **1 of 3** download notebooks; together they are the full BreastDCEDL dataset (23.85 GB, 2,070 patients):
`step1a_download_ispy1` (1.6 GB) + `step1b_download_ispy2` (13.6 GB) + `step1c_download_duke` (8.6 GB).
A Kaggle notebook can save at most 20 GB, so the full set cannot come out of a single notebook.
Import all three as **separate notebooks** and run them (in parallel is fine). Nothing needs editing.

1. Kaggle -> **Create -> New Notebook -> File -> Import Notebook** -> this file.
2. Session options: **Accelerator None**, **Internet ON**.
3. **Save Version -> Save & Run All (Commit)**; you can close the browser.
4. When finished: open the version -> **Output** -> log ends with `ALL MD5 OK` -> **New Dataset** named
   **`mnj-raw-{cohort}`** (Private)."""
    )
    cells[1] = code(f'''COHORT = "{cohort}"     # fixed for this notebook; the other cohorts have their own step1 notebook
PARTS = 8''')
    return cells


NOTEBOOKS = {"step0_demo_download_check.ipynb": NB00,
             "step1a_download_ispy1.ipynb": step1_for("ispy1", "a", "1.6 GB incl. metadata + weights"),
             "step1b_download_ispy2.ipynb": step1_for("ispy2", "b", "13.6 GB"),
             "step1c_download_duke.ipynb": step1_for("duke", "c", "8.6 GB"),
             "step2_build_cache_v2.ipynb": NB02, "step3_input_diagnostics.ipynb": NB01,
             "step4_probe_sweep.ipynb": NB03, "step5_finetune_vit.ipynb": NB04,
             "step6_reproduce_akula_cache_v2.ipynb": NB06, "step7_regularisation_and_fusion.ipynb": NB07,
             "step8_statistics_loco_final_test.ipynb": NB08,
             "step9_features_combat_per_slice.ipynb": NB09, "step10_per_slice_vit_deep_combat.ipynb": NB10,
             "step11_radiomics2_vit_fusion.ipynb": NB11, "step12_medical_slice_transformer.ipynb": NB12,
             "step13_ssl3d_subtype_stacking.ipynb": NB13,
             "step14_residual_3d_cnn.ipynb": NB14, "step15_final_model_trust_report.ipynb": NB15,
             "step16_foundation_model_benchmark.ipynb": NB16,
             "step17_explainability_fairness_metrics.ipynb": NB17,
             "step18_robustness_ood_uncertainty_policy.ipynb": NB18}


def main():
    for old in [*HERE.glob("0*_*.ipynb"), HERE / "step1_download_full_dataset.ipynb"]:   # earlier names
        old.unlink(missing_ok=True)
    for name, cells in NOTEBOOKS.items():
        (HERE / name).write_text(json.dumps(notebook(cells), indent=1) + "\n", encoding="utf-8")
        print("wrote", name)


if __name__ == "__main__":
    main()
