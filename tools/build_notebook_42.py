"""Generate notebooks/42_long_runs_and_drive_cycle_export.ipynb (run once on Kaggle, internet ON, GPU off)."""
from pathlib import Path
import nbformat as nbf

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = [
md("""# Long Runs, Full-Life Tier C and Drive-Cycle Ageing Data (run once on Kaggle)

Faculty review of Draft 11 needs data the existing bundles do not have:

1. **Long consecutive runs** of the HUST and XJTU validation and test cells (3 runs of 30 consecutive cycles), for the stealth drift over 25 cycles and the anchor twin (comment 21).
2. **Full-life consecutive streams of all Tier C cells** (up to 800 consecutive cycles from the start of life), for the gated refit over long ageing and its recovery rule (comment 8).
3. **Drive-cycle ageing datasets that are not yet in the corpus** (comment 7: the twin must be shown on real drive profiles, or the title narrowed). Downloaded directly from their public repositories:
   * **RWTH ISEA EVERLASTING** (doi:10.4121/14307704, CC BY 4.0): 28 NCA/C+Si 18650 cells, CC-CV charge and a **recorded drive-cycle discharge**. The 4TU record holds no files; they are at publications.rwth-aachen.de/record/815749, which blocks scripts. **Optional:** download `TimeSeriesData.zip` there in a browser, upload it as a private Kaggle dataset with "everlasting" in its name and add it to this notebook.
   * **Stanford, Pozzato, Allam and Onori 2022** (OSF qsabn, Data in Brief 41:107995): 10 INR21700-M50T NMC cells, **UDDS-based real-driving discharge** (with regenerative pulses) and CC-CV charging over 23 months. Downloaded automatically: 92 processed `.mat` files of about 100 MB, each averaged to 4 s blocks and deleted after conversion (about 20-40 min).

Every external file is converted by a generic reader (column names matched by pattern, units read from the header). Everything it sees and decides is written to `external_report.md`; **if a dataset fails to convert, download that report** so the reader can be fixed.

Settings: **Internet ON** (Settings → Internet), **GPU off**, the `ev-battery` dataset added, the `github_token` secret attached. Outputs (download all three folders into `outputs/`): `real_bundle_long/`, `real_bundle_tierc_life/`, `real_bundle_drive/` and the report."""),
code("""import os, sys, subprocess, json, re, time, zipfile, io
from pathlib import Path
import numpy as np, pandas as pd

KAGGLE_ENV = Path('/kaggle').is_dir()
if KAGGLE_ENV:
    clone = Path('/kaggle/working/EV-Battery-Framework')
    if not (clone / 'src' / 'battery_loader' / 'bundle.py').is_file():
        try:
            from kaggle_secrets import UserSecretsClient
            token = UserSecretsClient().get_secret('github_token')
            repo_url = f'https://{token}@github.com/TridentifyIshaan/EV-Battery-Framework.git'
        except Exception:
            repo_url = 'https://github.com/TridentifyIshaan/EV-Battery-Framework.git'
        BRANCH = 'phase1-inputs-fix'   # the revision branch; falls back to the default branch once merged
        env = dict(os.environ, GIT_TERMINAL_PROMPT='0')
        r = subprocess.run(['git', 'clone', '--depth', '1', '--branch', BRANCH, repo_url, str(clone)], timeout=600, env=env)
        if r.returncode != 0:
            subprocess.run(['git', 'clone', '--depth', '1', repo_url, str(clone)], check=True, timeout=600, env=env)
    sys.path.insert(0, str(clone / 'src'))
    WORK = Path('/kaggle/working'); RAW = Path('/tmp/external_raw')
    CORPUS = '/kaggle/input/datasets/ishaanfinity/ev-battery/Datasets'
    if not Path(CORPUS).exists():
        CORPUS = None
else:
    repo_root = Path.cwd().resolve(); repo_root = repo_root if (repo_root / 'src').is_dir() else repo_root.parent
    sys.path.insert(0, str(repo_root / 'src'))
    WORK = repo_root / 'outputs'; RAW = repo_root / 'scratch' / 'external_raw'; CORPUS = None
RAW.mkdir(parents=True, exist_ok=True)
from battery_loader import DataSource, list_cells, TrustTier, make_cell_splits
from battery_loader.bundle import extract_cell, extract_frame, write_bundle
REPORT = []
# Sections 2 and 3 finished in the first Kaggle run (real_bundle_long, real_bundle_tierc_life are in that
# version's output). Set these to True only if those folders need to be rebuilt.
DO_LONG, DO_TIERC = False, False
def log(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); REPORT.append(s)
SRC = DataSource.auto(CORPUS)
log("Corpus:", repr(SRC))"""),
md("## 1. Same split as Notebooks 05, 12 and 21"),
code("""tier_v = [c for ds in ['Stanford', 'HUST', 'XJTU', 'Farasis'] for c in list_cells(SRC, ds)
          if c.meta.get('trust_tier') is TrustTier.VALIDATION]
splits = make_cell_splits(tier_v, train_frac=0.7, val_frac=0.15, test_frac=0.15, seed=42)
long_cells = {s: [c for c in getattr(splits, s) if c.dataset_id in ('HUST', 'XJTU')] for s in ('val', 'test')}
control = []
for ds in ['SDU', 'SNL_LFP', 'UL_Purdue', 'RWTH']:
    cs = [c for c in list_cells(SRC, ds) if c.meta.get('trust_tier') is TrustTier.CONTROL][:15]
    control += cs
log({s: len(v) for s, v in long_cells.items()}, "HUST/XJTU cells for long runs;", len(control), "Tier C cells")"""),
code("""from concurrent.futures import ThreadPoolExecutor
def extract_many(jobs, **kw):
    out = []
    def one(job):
        split, c = job
        try:
            return extract_cell(SRC, c, split, **kw)
        except Exception as e:
            from battery_loader.bundle import _empty
            return _empty(str(c), {"cell": str(c), "dataset": c.dataset_id, "split": split, "skipped": f"{type(e).__name__}: {e}"[:200]})
    t0 = time.time()
    with ThreadPoolExecutor(4) as pool:
        for k, r in enumerate(pool.map(one, jobs), 1):
            a = r.audit
            log(f"[{k}/{len(jobs)}] {a.get('split')} {r.cell}: " + (f"SKIPPED {a['skipped']}" if 'skipped' in a else
                f"{a.get('complete_cycles')} complete cycles, {a.get('runs')} runs of {a.get('run_len')}") + f" | {(time.time() - t0) / 60:.1f} min")
            out.append(r)
    return out"""),
md("## 2. Long runs of HUST and XJTU (3 runs of 30 consecutive cycles)"),
code("""res_long = extract_many([(s, c) for s, cs in long_cells.items() for c in cs], n_runs=3, run_len=30, max_rows_per_cycle=1000) if DO_LONG else []"""),
md("## 3. Full-life Tier C (one run of up to 800 consecutive cycles from the start)"),
code("""if DO_TIERC:
    res_life = extract_many([("control", c) for c in control], n_runs=1, run_len=800, max_rows_per_cycle=1000)
    m = write_bundle(res_life, {"control": [str(c) for c in control]}, WORK / "real_bundle_tierc_life",
                     {"extract": {"n_runs": 1, "run_len": 800, "max_rows_per_cycle": 1000}})
    log("✓ real_bundle_tierc_life:", sum(1 for a in m["audit"] if "skipped" not in a), "cells")"""),
md("## 4. Download the external drive-cycle ageing datasets"),
code("""import urllib.request
UA = {"User-Agent": "research-notebook"}
def get_json(url):
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=120) as r:
        return json.loads(r.read().decode())
def download(url, dest, size=None, tries=6):
    dest = Path(dest)
    if dest.is_file() and (size is None or dest.stat().st_size == size):
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(tries):
        try:
            t0 = time.time()
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=600) as r, open(dest, "wb") as f:
                while True:
                    chunk = r.read(1 << 22)
                    if not chunk:
                        break
                    f.write(chunk)
            log(f"  downloaded {dest.name}: {dest.stat().st_size / 1e6:.1f} MB in {time.time() - t0:.0f} s")
            return dest
        except Exception as e:
            log(f"  {dest.name}: attempt {attempt + 1} failed ({type(e).__name__}: {str(e)[:100]})")
            time.sleep(min(120, 15 * (attempt + 1)))
    raise IOError(f"could not download {url}")

def expand_zips(paths, dest):
    # unzip (also zips inside zips) and return every plain file
    out, todo = [], [Path(p) for p in paths]
    while todo:
        p = todo.pop()
        if p.is_dir():
            todo += [q for q in p.rglob("*") if q.is_file()]
        elif p.suffix.lower() == ".zip":
            d = Path(dest) / p.stem
            if not d.is_dir():
                with zipfile.ZipFile(p) as z:
                    z.extractall(d)
            todo += [q for q in d.rglob("*") if q.is_file()]
        else:
            out.append(p)
    return sorted(set(out))

def block_average(df, block_s=4.0):
    # mean over fixed time blocks: keeps the charge throughput (a plain subsample would alias the drive-cycle current)
    t = df["time_s"].to_numpy(float)
    keep = np.isfinite(t)
    df, t = df.loc[keep].reset_index(drop=True), t[keep]
    if len(t) < 2 or np.nanmedian(np.diff(t)) >= block_s / 2:
        return df
    b = np.floor((t - t[0]) / block_s).astype(np.int64)
    edges = np.r_[0, np.flatnonzero(np.diff(b)) + 1]
    out = {}
    for c in df.columns:
        x = pd.to_numeric(df[c], errors="coerce").to_numpy(float)
        if c in ("cycle_index", "step"):
            out[c] = x[edges]; continue
        fin = np.isfinite(x)
        n = np.add.reduceat(fin.astype(float), edges)
        out[c] = np.where(n > 0, np.add.reduceat(np.where(fin, x, 0.0), edges) / np.maximum(n, 1), np.nan)
    return pd.DataFrame(out)

ext_files, onori_frames = {}, {}

# --- RWTH ISEA EVERLASTING -------------------------------------------------------------
# The 4TU record (doi:10.4121/14307704) is a metadata record only; the files are on
# publications.rwth-aachen.de/record/815749, which serves a browser check that scripts cannot pass.
# Download TimeSeriesData.zip there in a browser, upload it as a private Kaggle dataset whose name
# contains "everlasting", and add it to this notebook. It is picked up here from /kaggle/input.
def find_input_dir(word):
    root = Path("/kaggle/input") if KAGGLE_ENV else repo_root / "scratch"
    hits = []
    if root.is_dir():
        for d, sub, files in os.walk(root):
            sub[:] = [s for s in sub if "ev-battery" not in s.lower()]
            if word in Path(d).name.lower():
                hits.append(Path(d)); sub[:] = []
    return hits
ev_dirs = find_input_dir("everlasting")
if ev_dirs:
    ext_files["EVERLASTING"] = expand_zips(ev_dirs, RAW / "EVERLASTING")
    log("EVERLASTING input:", [str(d) for d in ev_dirs], len(ext_files["EVERLASTING"]), "files")
else:
    log("EVERLASTING: not attached (see the note in section 4); skipped")

# --- Stanford Onori UDDS (OSF qsabn, files on the project's Dropbox storage) -----------------
# The paper's data-accessibility field gives the view-only link https://osf.io/qsabn/?view_only=<key>.
ONORI_NODE, ONORI_KEY = "qsabn", "2a03b6c78ef14922a3e244f3d549de78"
def osf_items(url):
    while url:
        page = get_json(url)
        yield from page["data"]
        url = page["links"].get("next")
# (Cycling_k, OSF file id) of every processed file, listed once on 26 Nov 2026: the OSF Dropbox
# listing often answers 500, while the file downloads themselves are reliable.
ONORI_FILE_IDS = {
    'G1': [(1, '26mc5'), (2, 'zc784'), (3, '8rcvx'), (4, 'y3hwp'), (5, 'hv9ct'), (6, 'frgev'), (7, 'zmp65'), (8, '2u6qz'), (9, 'bhaet'), (10, 'c97yx')],
    'V4': [(1, '8z6w3'), (2, 'n98fs'), (3, 'uy9zt'), (4, 'xvmzc'), (5, '98ec7'), (6, 'naxw9'), (7, 'h7eq5'), (8, 'm56ng'), (9, 'apm7z'), (10, 'kcy79')],
    'V5': [(1, 'tue8z'), (2, 'aurpw'), (3, 'g8bwv')],
    'W10': [(1, 'g6yu2'), (2, '578hz'), (3, 'vp9zk'), (4, 'zcknf'), (5, '6nbq3'), (6, 't9df2'), (7, 'vw9n8'), (8, '8t6fk'), (9, '6tevf'), (10, 'r7zp9'), (11, 'w3hyn'), (12, 'thbs4'), (13, 'ajsnm'), (14, 'rjzwy')],
    'W3': [(1, 'fr72v'), (2, '56qyj')],
    'W4': [(1, 'htq2x'), (2, '6jx7u'), (3, '92wez'), (4, '93n7c'), (5, '6ynu9'), (6, '5u8jx'), (7, 'nyu6r')],
    'W5': [(1, 'xvf9m'), (2, 'hucyr'), (3, '3zk4x'), (4, '2fwh4'), (5, 'hqpsz'), (6, 'cjeh8'), (7, 'gbmnc'), (8, 'tdern'), (9, 'gbemr'), (10, 'whrn7'), (11, 'sgc7t'), (12, 'astgd'), (13, '2wazx'), (14, 'fuy4s')],
    'W7': [(1, 'wh6cd'), (2, 'qkyfv'), (3, '8zmvy'), (4, 'vr9sf')],
    'W8': [(1, 'xwqzs'), (2, 'yqdba'), (3, 'u468c'), (4, 'kws7f'), (5, '2fqrz'), (6, 'z52w6'), (7, '2q43h'), (8, 'npjhr'), (9, 'p8uge'), (10, '927ck'), (11, 'zdk45'), (12, 'nbfvm'), (13, 'j46p7'), (14, '8ke5g')],
    'W9': [(1, '7zewy'), (2, 'vaymq'), (3, 'gxdm6'), (4, '8mtvh'), (5, '923m7'), (6, 'grdw8'), (7, 'u6tqa'), (8, 'a8cvp'), (9, 'tb7xj'), (10, 'ag2fn'), (11, '32xkh'), (12, 's5k89'), (13, 'ayq8f'), (14, 'jpqt4')],
}
def onori_files():
    url = lambda fid: f"https://osf.io/download/{fid}/?view_only={ONORI_KEY}"
    return {c: [(k, url(fid)) for k, fid in v] for c, v in ONORI_FILE_IDS.items()}
def load_onori(path, block_s=4.0):
    from scipy.io import loadmat
    m = loadmat(path, squeeze_me=True)
    g = lambda p: np.asarray(next(v for k, v in m.items() if k.startswith(p)), float)
    df = pd.DataFrame({"time_s": g("t_"), "voltage_V": g("V_"), "current_A": g("I_"), "step": g("Step_Index")})
    df = df[df["voltage_V"] > 1.0]                      # the first sample of each file is all zeros
    df = block_average(df, block_s)
    st = df["step"].to_numpy()
    # one cycle = CC discharge to 80 % SoC (step 13) + UDDS drive to 20 % (step 14) + CC-CV charge
    start = (st == 13) & (np.r_[-1, st[:-1]] != 13)
    df["cycle_index"] = np.cumsum(start).astype(float)
    return df.drop(columns="step")
def onori_cell(cell, parts):
    frames, t_end, c_off = [], 0.0, 0
    for k, url in parts:
        p = RAW / "ONORI_UDDS" / f"Cycling_{k}_{cell}.mat"
        try:
            download(url, p)
            df = load_onori(p)
        except Exception as e:
            log(f"  ONORI {cell} Cycling_{k}: failed ({type(e).__name__}: {str(e)[:120]})"); continue
        finally:
            p.unlink(missing_ok=True)
        # cycling blocks are chained; the diagnostic tests between them are in other files
        df["time_s"] = df["time_s"] - df["time_s"].iloc[0] + t_end + 4.0
        df["cycle_index"] = df["cycle_index"] + c_off
        t_end, c_off = float(df["time_s"].iloc[-1]), int(df["cycle_index"].max()) + 1
        frames.append(df)
        log(f"  ONORI {cell} Cycling_{k}: {len(df)} rows, {int(df['cycle_index'].nunique())} cycles")
    return pd.concat(frames, ignore_index=True) if frames else None
try:
    onori = onori_files()
    log("ONORI_UDDS:", {c: len(v) for c, v in onori.items()}, "cycling files per cell")
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(3) as pool:
        for cell, df in zip(onori, pool.map(lambda c: onori_cell(c, onori[c]), onori)):
            if df is not None:
                onori_frames[cell] = df
except Exception as e:
    log("Onori download failed:", repr(e)[:300])"""),
md("""## 5. Generic reader: any CSV, Excel or MAT time series to the canonical columns

Columns are matched by name (time, voltage, current, temperature, capacity, cycle); units are read from the column name (ms, min, h, mA, mV, mAh). The reader logs every match, so a wrong guess is visible in the report."""),
code("""PATTERNS = {
    "time_s": [r"^test.?time", r"^prog.?time", r"^time", r"zeit", r"^t$", r"timestamp", r"datetime", r"date.?time"],
    "voltage_V": [r"^volt", r"^voltage", r"spannung", r"^u$", r"^v$", r"^ecell", r"^u.?cell"],
    "current_A": [r"^curr", r"^current", r"strom", r"^i$", r"^i.?cell"],
    "temperature_C": [r"temp", r"^t.?cell", r"^t_?surf"],
    "capacity_Ah": [r"^dis.*cap", r"^cap", r"^ah", r"kapaz", r"^q$"],
    "cycle_index": [r"^cycle.?(index|number|no|nr)?$", r"^zyklus"],
}
def _clean(name):
    return re.sub(r"\\s+", " ", str(name)).strip().lower()
def match_columns(cols):
    found, used = {}, set()
    for canon, pats in PATTERNS.items():
        for pat in pats:
            hit = [c for c in cols if c not in used and re.search(pat, _clean(c))]
            if canon == "time_s":
                hit = [c for c in hit if not re.search(r"step", _clean(c))]
            if hit:
                found[canon] = hit[0]; used.add(hit[0]); break
    return found
def unit_scale(col, canon):
    n = _clean(col)
    def has(u):
        return re.search(r"(^|[^a-z])" + u + r"([^a-z]|$)", n) is not None
    if canon == "time_s":
        if has("ms") or "millisec" in n: return 1e-3
        if has("min") or "minute" in n: return 60.0
        if has("h") or "hour" in n: return 3600.0
    if canon == "current_A" and has("ma"): return 1e-3
    if canon == "voltage_V" and has("mv"): return 1e-3
    if canon == "capacity_Ah" and has("mah"): return 1e-3
    return 1.0

def read_table(path):
    p = str(path).lower()
    if p.endswith(".parquet"):
        return pd.read_parquet(path)
    if p.endswith((".xlsx", ".xls")):
        return pd.read_excel(path)
    if p.endswith(".mat"):
        try:
            from scipy.io import loadmat
            m = loadmat(path, squeeze_me=True, struct_as_record=False)
            arrays = {}
            def visit(obj, prefix=""):
                if hasattr(obj, "_fieldnames"):
                    for f in obj._fieldnames:
                        visit(getattr(obj, f), prefix + f + ".")
                elif isinstance(obj, np.ndarray) and obj.dtype.kind in "fiu" and obj.ndim == 1 and obj.size > 100:
                    arrays[prefix.rstrip(".")] = obj.astype(float)
            for k, v in m.items():
                if not k.startswith("__"):
                    visit(v, k + ".")
        except NotImplementedError:          # MATLAB v7.3 = HDF5
            import h5py
            arrays = {}
            with h5py.File(path, "r") as f:
                def grab(name, obj):
                    if isinstance(obj, h5py.Dataset) and obj.dtype.kind in "fiu" and obj.size > 100 and min(obj.shape) == 1:
                        arrays[name] = np.asarray(obj).ravel().astype(float)
                f.visititems(grab)
        if not arrays:
            return pd.DataFrame()
        n = pd.Series({k: len(v) for k, v in arrays.items()}).value_counts().idxmax()
        return pd.DataFrame({k.split(".")[-1] if sum(kk.split(".")[-1] == k.split(".")[-1] for kk in arrays) == 1 else k: v
                             for k, v in arrays.items() if len(v) == n})
    # text: find the header line (the first line naming both a voltage and a current column)
    with open(path, "r", errors="replace") as f:
        head = [next(f, "") for _ in range(80)]
    hdr = next((k for k, l in enumerate(head) if re.search(r"volt|spannung", l, re.I) and re.search(r"curr|strom", l, re.I)), 0)
    line = head[hdr]
    sep = max((";", ",", "\\t"), key=line.count) if any(c in line for c in ";,\\t") else r"\\s+"
    data = head[hdr + 1] if hdr + 1 < len(head) else ""
    decimal = "," if sep != "," and re.search(r"\\d,\\d", data) else "."
    df = pd.read_csv(path, sep=sep, skiprows=hdr, low_memory=False, on_bad_lines="skip", decimal=decimal,
                     engine="python" if sep == r"\\s+" else "c")
    return df

def to_canonical(df, where):
    cols = list(df.columns); mp = match_columns(cols)
    out = pd.DataFrame(index=df.index)
    for canon, col in mp.items():
        x = df[col]
        if canon == "time_s" and not pd.api.types.is_numeric_dtype(x):
            ts = pd.to_datetime(x, errors="coerce")
            if ts.notna().mean() > 0.9:
                out[canon] = (ts - pd.Timestamp("1970-01-01")).dt.total_seconds(); out.attrs["absolute_time"] = True; continue
            # durations like "0:01:23.5" or "1 days 00:01:23"
            td = pd.to_timedelta(x, errors="coerce")
            if td.notna().mean() > 0.9:
                out[canon] = td.dt.total_seconds(); continue
        out[canon] = pd.to_numeric(x, errors="coerce") * unit_scale(col, canon)
    log(f"    {where}: {len(df)} rows; columns {cols[:14]}{' ...' if len(cols) > 14 else ''} -> {mp}")
    return out, mp"""),
md("""## 6. Group files into cells, convert, extract

A cell is one file, or one folder when a folder holds several files of the same cell (concatenated in name order on one stitched clock). EVERLASTING is split 70/15/15 by cell (seed 42) like the Tier V datasets, so it has its own validation cells; the Onori cells (10) are kept as one `field` group scored with the pooled detector."""),
code("""PART_RE = r"[_\\-\\s.]*(part|teil|segment|seg|p)[_\\-\\s]*\\d+$"
def cell_groups(files):
    # one file = one cell, except (a) files whose names differ only by a part number (part1, part2, ...)
    # and (b) folders whose name looks like a cell id (contains a digit) holding several files
    files = [f for f in files if f.suffix.lower() in (".csv", ".txt", ".mat", ".xlsx", ".xls", ".parquet")]
    by_dir = {}
    for f in files:
        by_dir.setdefault(f.parent, []).append(f)
    groups = {}
    for d, fs in by_dir.items():
        if len(fs) > 1 and re.search(r"\\d", d.name):
            groups[d.name] = sorted(fs); continue
        for f in fs:
            key = re.sub(PART_RE, "", f.stem, flags=re.I) or f.stem
            groups.setdefault(key if key != f.stem else f.stem, []).append(f)
    return {k: sorted(v) for k, v in groups.items()}

def convert_group(name, files):
    parts = []
    for f in files:
        try:
            raw = read_table(f)
        except Exception as e:
            log(f"    {f.name}: unreadable ({type(e).__name__}: {str(e)[:120]})"); continue
        if raw.empty:
            log(f"    {f.name}: no numeric table"); continue
        df, mp = to_canonical(raw, f.name)
        if not {"voltage_V", "current_A"} <= set(mp):
            log(f"    {f.name}: no voltage/current columns found; skipped"); continue
        parts.append(df)
    if not parts:
        return None
    if all(pp.attrs.get("absolute_time") for pp in parts):
        # wall-clock timestamps: put the pieces in time order, then measure from the first sample
        parts.sort(key=lambda pp: float(pp["time_s"].dropna().iloc[0]) if pp["time_s"].notna().any() else np.inf)
        t0 = float(parts[0]["time_s"].dropna().iloc[0])
        for pp in parts:
            pp["time_s"] = pp["time_s"] - t0
    else:
        # per-file clocks: chain the pieces in name order
        for k in range(1, len(parts)):
            if "time_s" in parts[k] and parts[k]["time_s"].notna().any() and parts[k - 1]["time_s"].notna().any():
                parts[k]["time_s"] = parts[k]["time_s"] - parts[k]["time_s"].dropna().iloc[0] + \
                    float(parts[k - 1]["time_s"].dropna().iloc[-1]) + 1.0
    df = pd.concat(parts, ignore_index=True)
    if "cycle_index" in df and len(parts) > 1:
        df = df.drop(columns="cycle_index")       # per-file counters restart; let the segmenter find cycles
    return df

SPLIT_FRACS = (0.7, 0.15, 0.15)
def assign_splits(names, seed=42, fracs=SPLIT_FRACS):
    rng = np.random.default_rng(seed); names = sorted(names); order = rng.permutation(len(names))
    n_tr = int(round(fracs[0] * len(names))); n_va = int(round(fracs[1] * len(names)))
    return {names[j]: ("train" if k < n_tr else "val" if k < n_tr + n_va else "test") for k, j in enumerate(order)}

res_drive, drive_splits = [], {}
from battery_loader import bundle as _bundle
_bundle.DATASET_CHEMISTRY.update({"EVERLASTING": "NMC", "ONORI_UDDS": "NMC"})   # NCA and NMC share the NMC voltage grid
DRIVE_KW = dict(n_runs=6, run_len=10, max_rows_per_cycle=12000)   # 4 s blocks: a whole drive cycle is kept
def add_drive(df, ds, g, split):
    r = extract_frame(df, f"{ds}/{g}", ds, split, "F", **DRIVE_KW)
    a = r.audit
    log("    -> " + (f"SKIPPED {a['skipped']}" if "skipped" in a else
         f"{a.get('complete_cycles')}/{a.get('cycles')} complete cycles, time {a.get('time_source')}, "
         f"dt {a.get('median_dt_s')}, V {a.get('voltage_min')}..{a.get('voltage_max')}, I p01/p99 {a.get('current_p01')}/{a.get('current_p99')}, "
         f"discharge sign {a.get('discharge_sign')}"))
    res_drive.append(r); drive_splits.setdefault(split, []).append(f"{ds}/{g}")
for ds, files in ext_files.items():
    groups = cell_groups(files)
    log(f"{ds}: {len(groups)} candidate cells")
    split_of = assign_splits(groups)
    for g, fs in groups.items():
        log(f"  {ds}/{g}: {len(fs)} file(s)")
        df = convert_group(g, fs)
        if df is None:
            continue
        add_drive(block_average(df), ds, g, split_of[g]); del df
# Onori: 10 cells, 3 for validation (twin variant and thresholds on drive data), 7 for test
onori_split = assign_splits(onori_frames, fracs=(0.0, 0.3, 0.7))
for g, df in onori_frames.items():
    log(f"  ONORI_UDDS/{g}: {len(df)} rows")
    add_drive(df, "ONORI_UDDS", g, onori_split[g])
onori_frames.clear()
"""),
md("## 7. Write the bundles and the report"),
code("""if DO_LONG:
    m = write_bundle(res_long, {s: [str(c) for c in cs] for s, cs in long_cells.items()}, WORK / "real_bundle_long",
                     {"extract": {"n_runs": 3, "run_len": 30, "max_rows_per_cycle": 1000}})
    log("✓ real_bundle_long:", sum(1 for a in m["audit"] if "skipped" not in a), "cells")
if any(len(r.cycles) for r in res_drive):
    m = write_bundle(res_drive, drive_splits, WORK / "real_bundle_drive",
                     {"extract": {**DRIVE_KW, "block_average_s": 4.0},
                      "notes": {"ONORI_UDDS": "cycles cover 80 % -> 20 % SoC plus charge; 'capacity' is partial-window throughput, not SoH"},
                      "sources": {"EVERLASTING": "doi:10.4121/14307704 -> publications.rwth-aachen.de/record/815749 (CC BY 4.0)",
                                  "ONORI_UDDS": "osf.io/qsabn (view-only link in Data in Brief 41:107995)"}})
    log("✓ real_bundle_drive:", sum(1 for a in m["audit"] if "skipped" not in a), "cells", {k: len(v) for k, v in drive_splits.items()})
else:
    log("✗ no drive-cycle cell converted; download external_report.md")
(WORK / "external_report.md").write_text("\\n".join(REPORT))
for d in ("real_bundle_long", "real_bundle_tierc_life", "real_bundle_drive"):
    p = WORK / d
    if p.is_dir():
        log(d, {f.name: f"{f.stat().st_size / 1e6:.0f} MB" for f in p.iterdir()})"""),
]
nb = nbf.v4.new_notebook(cells=cells, metadata={
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python"}})
nbf.write(nb, Path(__file__).resolve().parents[1] / "notebooks" / "42_long_runs_and_drive_cycle_export.ipynb")
print("wrote notebooks/42_long_runs_and_drive_cycle_export.ipynb")
