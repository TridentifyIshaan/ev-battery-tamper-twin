# Code Guide — The Loader and the Trust Partition

How the seven code files work, one at a time.

These files do **two jobs**:

1. **Partition the datasets** into five trust tiers, and make the quarantine a rule the code
   enforces rather than a promise a human remembers.
2. **Load fourteen labs' incompatible files under one schema**, so every table that comes out
   has the same six columns, in the same order, in the same units.

Companion documents: [DATASETS.md](DATASETS.md) says *what* each dataset contains,
[ARCHITECTURE.md](ARCHITECTURE.md) says *why* the tiers exist, and
[DIAGRAMS-EXPLAINED.md](DIAGRAMS-EXPLAINED.md) explains the pictures. This one says *how the
code does it*.

---

## 1. The 30-second mental model

```
                   sources.py          registry.py         adapters.py
                  (where files are)   (facts per dataset)  (how to read one)
                         │                    │                    │
   your code ──► loader.py ──────────────────┴────────────────────┘
                    │
                    ├─ list_cells(src, "HUST")  ──► [CellRef, CellRef, ...]
                    └─ load_cell(src, cellref)  ──► DataFrame (6 canonical columns)
                                                     + df.attrs (tier, capabilities)
                                                          │
                                                          ▼
                                              assert_attackable(df)
                                              raises if the tier is T
```

Five files, five distinct responsibilities, and deliberately no overlap:

| File | Its one job | Knows about |
|---|---|---|
| `schema.py` | Defines the vocabulary: tiers, canonical columns, capability flags | Nothing else |
| `sources.py` | Finds the files and reads bytes | Paths only — never columns |
| `registry.py` | Stores the per-dataset facts as data, not code | Column names, units, tiers |
| `adapters.py` | Turns one lab's files into the canonical frame | Pandas, the registry |
| `loader.py` | The public API; ties the four together | All of the above |

The important structural decision: **`registry.py` holds data, `adapters.py` holds
behaviour.** Adding a normal dataset means adding a data entry, not writing code. Only a
genuinely weird layout needs a new adapter function. That's why 12 of the 17 registered views
share one adapter.

---

## 2. `src/battery_loader/schema.py` — the vocabulary

**62 lines. No logic, no I/O — just definitions everything else agrees on.**

### `TrustTier` — the five-way partition

```python
class TrustTier(str, Enum):
    CALIBRATION = "T"   # calibrates M1. Quarantined from all attack simulation.
    FIELD       = "F"   # stands in for live telemetry. The attack simulator runs here.
    VALIDATION  = "V"   # held-out evaluation for M2 / M3.
    CONTROL     = "C"   # genuine degradation that must NOT be flagged as an attack.
    TRANSFER    = "X"   # non-Li chemistries, reported separately.
```

Two design points worth noticing:

- It inherits from **`str`** as well as `Enum`. That means `TrustTier.FIELD == "F"` is true,
  so the tier prints readably, serialises to JSON, and works in a CSV — while still being a
  real type that a static checker and an `is` comparison can rely on.
- It is an **enum, not a string constant**. A typo like `tier="Y"` cannot be constructed. This
  is the first of the three layers that make the quarantine real (see §8).

### `CANONICAL_COLUMNS` — the contract

```python
CANONICAL_COLUMNS = [
    "time_s", "voltage_V", "current_A", "temperature_C", "capacity_Ah", "cycle_index",
]
```

Six columns, always in this order. The comment above it states the rule that makes it usable:

> Missing channels are all-NaN rather than absent, so downstream code can rely on the shape.

This is the single most consequential decision in the codebase. HUST has no temperature
sensor — but a HUST frame still has a `temperature_C` column, full of NaN. The consequence:
**no downstream code ever branches on which lab produced the data.** It reads six columns, and
when it specifically needs a channel, it checks the capability flag instead.

The alternative — omitting missing columns — would force every model, every plot and every
feature function to defensively check `if "temperature_C" in df.columns`. That check would
eventually be forgotten somewhere, and the failure would be silent.

### `Capabilities` — what a dataset physically supports

```python
@dataclass(frozen=True)
class Capabilities:
    temperature: bool = False
    measured_ir: bool = False
    eis: bool = False
    dynamic_load: bool = False
```

This is the D5 matrix from the diagrams, expressed as a type. Four flags, all defaulting to
`False`, so a new dataset claims nothing until someone verifies it.

The docstring gives the reasoning: M1's thermal sub-model cannot run without temperature, so
asking for it on HUST is **a bug, not a degraded result**. The flag lets the caller find out
*before* building the model, rather than discovering an all-NaN column halfway through a fit.

`frozen=True` makes it immutable and hashable — a capability set cannot be accidentally
mutated by code that received it.

### `CellRef` — the address of one cell

```python
@dataclass(frozen=True)
class CellRef:
    dataset_id: str
    cell_id: str
    paths: tuple[str, ...] = ()
    group_id: str | None = None   # Farasis: split on this, not cell_id
    meta: dict = field(default_factory=dict)
```

A lightweight handle: which dataset, which cell, which files back it, and a `meta` dict that
carries the resolved trust tier. Note `paths` is a **tuple**, not a list — one cell's data
often lives across several files (NASA splits charge and discharge; SDU has two life phases),
and a tuple keeps the reference immutable.

`group_id` exists for Farasis, where cells within a group are near-identical siblings and
splitting by cell would still leak. **See §9 — the field is declared but not yet populated.**

---

## 3. `src/battery_loader/sources.py` — finding the files

**120 lines. Answers exactly one question: given a relative path, give me the bytes.**

### Why this file exists at all

The same code has to run in three environments:

- A Kaggle notebook, where the corpus is mounted under `/kaggle/input/<something>/Datasets/`
- A local machine with an extracted `Datasets/` folder
- A local machine with only the 41 GB `Datasets.zip`, unextracted

Without this abstraction, every adapter would need path-handling logic and an environment
check. Instead, **no path handling leaks into the adapters at all** — they call
`src.open(path)` and get a file-like object.

### The abstract base

```python
class DataSource(ABC):
    def glob(self, pattern) -> list[str]: ...
    def read_bytes(self, path) -> bytes: ...
    def exists(self, path) -> bool: ...
    def open(self, path) -> io.BytesIO:
        return io.BytesIO(self.read_bytes(path))
```

Three abstract methods, one concrete convenience. Paths are always posix-style and always
relative to the folder *containing* `Datasets/`, e.g. `"Datasets/HUST/1-1/data.parquet"`.
That single convention is what lets the two implementations be interchangeable.

### `DataSource.auto()` — the search order

```python
1. an explicit hint, if you passed one
2. /kaggle/input/*/Datasets/      (the Kaggle case)
3. ./Datasets/                    (extracted, cwd)
4. ./Datasets.zip                 (unextracted, cwd)
5. the same two, relative to the package location
```

It walks these in order and returns the first that exists. If none does, it raises
`FileNotFoundError` with **an actionable message** naming the fix:

> `Corpus not found. Attach the Kaggle dataset, or pass an explicit path: DataSource.auto('/path/to/Datasets.zip')`

The hint branch is also forgiving: it accepts either the folder containing `Datasets/` or the
`Datasets/` folder itself, normalising with `p if p.name != "Datasets" else p.parent`. A small
thing, but it removes the most likely user error.

### `DirectorySource` — the extracted case

A thin wrapper over `pathlib`. `glob()` returns paths made relative to the root, so callers
never see absolute paths and results are portable between machines. It validates on
construction that `Datasets/` actually exists — failing at construction rather than at first
read.

### `ZipSource` — the unextracted case

The interesting one. It opens the zip once and caches the member list:

```python
self._zf = zipfile.ZipFile(self.zip_path)
self._names = [n for n in self._zf.namelist() if not n.endswith("/")]
```

The docstring explains why this is practical:

> Random access to a single member is cheap once the central directory is read.

A zip's central directory records the byte offset of every member, so reading one 12 MB file
out of a 41 GB archive does not decompress the other 41 GB. `glob()` uses `fnmatch` against
the cached name list — pure string matching, no disk access at all.

This is what makes it realistic to develop against the full corpus on a laptop without
unpacking it.

---

## 4. `src/battery_loader/registry.py` — the per-dataset facts

**341 lines, and most of them are data.** This is the biggest file and the one you will edit
most often.

### `DatasetSpec` — one dataset's complete description

```python
@dataclass(frozen=True)
class DatasetSpec:
    dataset_id: str
    tier: TrustTier                 # which experiments it may join
    capabilities: Capabilities      # what channels it actually has
    adapter: str                    # which reader function to use
    columns: dict[str, str] = {}    # canonical name -> source column name
    scale:   dict[str, float] = {}  # canonical name -> multiplier, applied AFTER renaming
    cell_glob: str = ""             # glob finding one cell's primary file
    exclude: str = ""               # substring; matching paths are dropped
    cell_id_re: str = ""            # regex with one group, to derive cell_id
    notes: str = ""                 # human-readable caveats
```

Two details in the field comments carry real weight:

- **`columns` maps canonical ← source**, not the other way round. That direction means the
  canonical name is the key, so you read a spec by asking "where does `voltage_V` come from
  here?" — which is the question you actually have.
- **`scale` is applied *after* renaming.** So the scale dict is keyed by canonical name too,
  and you never have to think about which source column a factor belongs to.

### The registration pattern

```python
DATASETS: dict[str, DatasetSpec] = {}

def _reg(spec: DatasetSpec) -> None:
    DATASETS[spec.dataset_id] = spec
```

Each dataset is one `_reg(DatasetSpec(...))` call. The file is organised by tier with comment
banners, so you can read it as a table of contents:

| Section | Registered views |
|---|---|
| Tier V — training and held-out validation | HUST, Stanford, Tongji, XJTU, Farasis |
| Tier C — genuine degradation control | SDU |
| Tier T / F — CALCE split by folder | CALCE_OCV, CALCE_DYNAMIC, Oxford |
| Tier X — chemistry transfer | ZNion, NAion, CALB |
| Special layouts | NASA_AGING, NASA_RANDOM, RWTH, RWTH_EIS, ISU_ILCC |

**17 registered views from 14 source datasets** — because four datasets are registered twice
under different roles.

### The four splits, and why each exists

**CALCE → `CALCE_OCV` (Tier T) + `CALCE_DYNAMIC` (Tier F).** The same lab, the same cell
model, opposite jobs. The OCV folders are lab reference data that calibrate M1; the drive-cycle
folders are the attack substrate. They share a `_CALCE_COLUMNS` dict (defined once at
line 157) but differ in tier, capabilities and glob. **This split is what forces the quarantine
to be enforced at folder granularity, not dataset granularity.**

**NASA → `NASA_AGING` (Tier T) + `NASA_RANDOM` (Tier F).** Aging campaigns with impedance
versus randomised usage. Different folders, different schemas, different adapters.

**RWTH → `RWTH` (Tier C) + `RWTH_EIS` (Tier T).** These two live in *the same flat folder*,
2,216 files intermixed. The split is done by string matching:

```python
RWTH:      cell_glob="...Rohdaten/*.parquet",     exclude="EIS"
RWTH_EIS:  cell_glob="...Rohdaten/*EIS*.parquet"
```

One globs everything and excludes `EIS`; the other globs only `EIS`. Together they partition
the folder exactly, with no file counted twice and none missed. This is what the `exclude`
field exists for — it has exactly one user.

**XJTU → one spec, re-tiered at runtime.** The odd one out. XJTU is registered once as Tier V
with the comment `# Batch-5 is overridden to FIELD below`. The override happens in
`loader.py`, not here — see §6.

### Unit scaling, and why it is at the top of the file

```python
MA_TO_A  = 1e-3
MAH_TO_AH = 1e-3
```

Defined once, at module top, used by four specs (HUST, Tongji, ZNion, Oxford). The module
docstring explains why this deserves prominence:

> For M2 a unit error is a degraded model; for M1 it is wrong physics.

A machine-learning model fed milliamps as amps learns a scaled relationship and still
half-works. A physics equation fed milliamps as amps produces a number that is simply wrong,
and it silently invalidates every residual downstream — which is the entire security signal.

### Column names are kept verbatim

Chinese headers (`电压/V`, `循环序号`), German headers (`Spannung`, `Strom`, `Zyklus`) and
awkward BioLogic names (`<I>/mA`, `Q discharge/mA.h`) are written out exactly as they appear
in the files. The docstring gives the reason:

> renaming files on disk would break the link back to their published documentation

So the translation lives in one place — this registry — and the files stay traceable to their
source papers.

### `notes` — the field that saves you later

Every spec carries a plain-English caveat. These are not decoration; they are the things that
will bite you:

- Farasis: *"Split by group index, not cell — group siblings are near-identical."*
- SDU: *"Same cell appears in both life phases; keep them on one side of a split."*
- CALCE_DYNAMIC: *"Internal_Resistance/AC_Impedance are all-zero placeholders."*
- Tongji: *"Source papers cite cells with '#'; files drop it."*

### The two accessors

```python
def spec(dataset_id) -> DatasetSpec   # lookup, with a helpful KeyError
def by_tier(tier) -> list[str]        # every dataset in one tier
```

`spec()` catches `KeyError` and re-raises it listing every known dataset — so a typo tells you
the valid options instead of just failing. The `from None` suppresses the noisy chained
traceback.

---

## 5. `src/battery_loader/adapters.py` — reading one lab's files

**179 lines. Six reader functions and three shared helpers.**

Every adapter has the identical signature:

```python
def adapter(src: DataSource, spec: DatasetSpec, paths: tuple[str, ...]) -> pd.DataFrame
```

and they are collected in a dict at the bottom:

```python
ADAPTERS = {"generic": generic, "nasa_aging": nasa_aging, "rwth": rwth,
            "rwth_eis": rwth_eis, "naion": naion, "isu": isu}
```

The registry names the adapter as a **string**, and `loader.py` looks it up here. That
indirection keeps the registry pure data — importable and inspectable without pulling in
pandas.

### The three shared helpers

**`_empty_canonical(n)`** builds an all-NaN frame with exactly the six canonical columns, of
length `n`. Every adapter starts from this. That is *mechanically* why missing channels always
come back as NaN rather than absent — the columns exist before any data is written into them.

**`_read_parquet(src, path, columns=None)`** reads through the `DataSource`, so it works
identically on a directory and inside a zip. The optional `columns` argument enables Parquet's
column projection — loading just voltage and current from a 12 GB dataset without touching the
other twenty columns.

**`_to_canonical(df, spec)`** is the heart of the whole design — the three transforms from
sheet S0, in eleven lines:

```python
out = _empty_canonical(len(df))                                   # start all-NaN
for canon, source_col in spec.columns.items():
    if source_col in df.columns:                                  # 1 RENAME
        out[canon] = pd.to_numeric(df[source_col], errors="coerce")   # 2 COERCE
for canon, factor in spec.scale.items():
    out[canon] = out[canon] * factor                              # 3 SCALE
return out[CANONICAL_COLUMNS]
```

Four things are happening here, and each one is deliberate:

1. **Start from all-NaN.** Any channel the spec doesn't map simply stays NaN.
2. **`if source_col in df.columns`** — a column named in the spec but absent from a particular
   file is tolerated, not fatal. Stanford relies on this: its spec maps `time_s: "test_time"`,
   but that column exists in only one of the two Stanford halves. The comment says so
   directly: `# absent in the Severson half; filled with NaN`.
3. **`errors="coerce"`** — this is what defeats the string-typed-numerics problem. RWTH's
   text values and its units row both become NaN rather than a silent `object`-dtype column
   that would poison every later arithmetic operation.
4. **`return out[CANONICAL_COLUMNS]`** — re-selects in canonical order, so column order is
   guaranteed regardless of the order the spec happened to list them in.

### `generic` — 12 of the 17 views

```python
def generic(src, spec, paths):
    frames = [_to_canonical(_read_parquet(src, p), spec) for p in paths]
    return pd.concat(frames, ignore_index=True) if frames else _empty_canonical()
```

Two lines. Read each file, canonicalise it, stack them. The `if frames else` guard means a
cell with no matching files returns a valid empty frame rather than raising inside `concat` —
so an empty result is caught by a test assertion with a clear message, not by a pandas
traceback.

This one function handles HUST, Stanford, Tongji, XJTU, Farasis, SDU, CALCE_OCV,
CALCE_DYNAMIC, Oxford, ZNion, CALB and NASA_RANDOM. That is the payoff of putting the
per-dataset facts in the registry: twelve labs, zero bespoke code.

### `nasa_aging` — files split by operation

NASA #5 stores one battery across `charge.parquet`, `discharge.parquet` and
`impedance_len*.parquet`, and **names the current column differently in each**. The adapter
globs only `discharge.parquet`, then reconstructs the sibling path by string substitution:

```python
for kind in ("discharge", "charge"):
    path = p.replace("discharge.parquet", f"{kind}.parquet")
    if not src.exists(path):
        continue
```

That `src.exists()` check is why `DataSource` exposes `exists()` at all — this is its only
caller. The current column is resolved with a fallback chain:

```python
df.get("Current_measured", df.get(load_col))
```

Prefer the measured current; fall back to the load/charge column depending on which file we're
in. `df.get()` returns `None` for a missing column rather than raising, and `pd.to_numeric`
turns `None` into an empty result — so the whole thing degrades to NaN instead of crashing.

### `rwth` and `_drop_units_row` — the invisible corruption

Row 0 of every RWTH file is a units header (`'V'`, `'A'`, `'Ah'`, `'TBAC1'`), not data. Left
in, it does not raise — it just quietly shifts every aggregate. The detection is
content-based, not positional:

```python
def _drop_units_row(df):
    first = df.iloc[0]
    for v in first:
        if isinstance(v, str) and v.strip() and not _looks_numeric(v):
            return df.iloc[1:].reset_index(drop=True)
    return df
```

It inspects row 0 and drops it **only if some cell is a non-numeric string**. It never
blindly drops the first row, so a file that lacks the header keeps all its data. `_looks_numeric`
is just a `float()` in a try/except — the numbers are stored as text but with ordinary dot
decimals, so no locale handling is needed. The docstring says so explicitly, which saves the
next reader from going looking for a comma-decimal bug that isn't there.

`rwth()` then duplicates the rename/coerce/scale loop rather than calling `_to_canonical` —
because it must drop the units row *between* reading and canonicalising.

**This function is directly pinned by a test.** `test_rwth_units_row_is_dropped` asserts mean
voltage lands in 2.0–4.5 V, which is exactly the assertion a leaked units row would break.

### `rwth_eis` — the schema that doesn't fit

Impedance sweeps have no meaningful voltage time series, so this adapter returns the canonical
frame (mostly NaN) and **appends five extra columns**: `freq_Hz`, `z_real_ohm`, `z_imag_ohm`,
`z_mag_ohm`, `z_phase_deg`.

That is legal because the contract is *"the first six columns are the canonical six"*, not
*"there are only six columns"* — and the test is written to match:

```python
assert list(df.columns)[:len(CANONICAL_COLUMNS)] == CANONICAL_COLUMNS
```

The `[:len(...)]` slice is the deliberate escape hatch that lets richer datasets carry extra
channels without breaking the shared contract.

### `naion` — two layouts, one adapter

Na-ion arrives in two different shapes: 60 flat files with Chinese headers, and 10 folders
with English headers. Rather than register two views, the adapter handles both by feature
detection.

It starts from `_to_canonical` (which handles the flat layout via the spec), then applies
three fixes:

```python
if "总时间(hh:mm:ss)" in df.columns:          # time as hh:mm:ss text
    out["time_s"] = _hhmmss_to_seconds(...)
for col in ("放电容量(Ah)", "充电容量(Ah)"):    # capacity as text, either polarity
    out["capacity_Ah"] = out["capacity_Ah"].fillna(vals)
if "Voltage/V" in df.columns:                # the English folder layout
    out["voltage_V"] = ...
```

`_hhmmss_to_seconds` routes through `pd.to_timedelta(...).dt.total_seconds()` — the correct
tool for the job, and it handles durations past 24 hours, which naive string splitting would
not. The `.fillna(vals)` on capacity is careful: it fills discharge capacity first and only
falls back to charge capacity where discharge is missing, rather than overwriting.

### `isu` — a different kind of data entirely

ISU-ILCC stores **Q–V curves**, not raw time series. The adapter maps `Q → capacity_Ah` and
`V → voltage_V`, guarded by a set containment check:

```python
if {"Q", "V"} <= set(df.columns):
```

If the pair isn't there, the frame stays all-NaN rather than half-populated. The remaining
columns are mapped opportunistically through a small tuple of pairs.

---

## 6. `src/battery_loader/loader.py` — the public API

**111 lines. Four public functions and one guard.** This is where the pieces meet.

### `list_cells(src, dataset_id)` — discovery

```python
sp = spec(dataset_id)
paths = src.glob(sp.cell_glob)              # 1. find files
if sp.exclude:
    paths = [p for p in paths if sp.exclude not in p]   # 2. drop excluded (RWTH)
grouped = {}
for p in paths:
    grouped.setdefault(_cell_id_for(dataset_id, p), []).append(p)   # 3. group by cell
```

Then for each group it builds a `CellRef` — **and this is where the runtime re-tiering
happens**:

```python
tier = sp.tier
# XJTU Batch-5 is random walk: Tier F, not V. See DATASETS.md.
if dataset_id == "XJTU" and _XJTU_RW.search(cell_paths[0]):
    tier = TrustTier.FIELD
```

`_XJTU_RW` is a module-level compiled regex (`re.compile(r"/Batch-5/")`). XJTU is one dataset
in the registry, but its Batch-5 cells are random-walk profiles that belong in the attack
substrate, while its other batches are validation data. The tier therefore cannot be a
property of the dataset — it has to be resolved **per cell, at list time**.

That is why `CellRef.meta` carries `trust_tier` at all: for sixteen views it equals
`spec.tier`, but for XJTU it doesn't, and the rest of the system must use the resolved value,
never the spec value. (This is the "18 tier slots from 17 views" line on sheet D0.)

### `_cell_id_for` — deriving a cell name from a path

Different labs put the cell identity in different places. This function encodes that, in
priority order:

1. If the spec has a `cell_id_re`, search the path with it. RWTH uses `r"sanyo (\d+)"`,
   because for RWTH **the filename is the metadata** — cell, phase, timestamp and procedure
   are all `=`-delimited in the name.
2. SDU gets a composite id: `f"{parts[-2]}/{parts[-1]}"` — the life phase folder *plus* the
   filename. Without the folder, cell `12` from the primary phase and cell `12` from second
   life would collide into one, silently merging two different life stages of the same cell
   into a single frame.
3. Most datasets use the parent directory name (`parts[-2]`).
4. Everything else falls back to the filename without its extension — which is right for
   Oxford, where the filename encodes both cell and cycle.

### `load_cell(src, cell)` — the whole point

```python
sp = spec(cell.dataset_id)
df = ADAPTERS[sp.adapter](src, sp, cell.paths)
df.attrs.update(
    dataset_id=cell.dataset_id,
    cell_id=cell.cell_id,
    trust_tier=cell.meta.get("trust_tier", sp.tier),   # resolved tier wins
    capabilities=sp.capabilities,
    source_paths=cell.paths,
)
return df
```

Three lines of dispatch, then the part that matters: **`df.attrs`**.

`attrs` is pandas' metadata dict, attached to the frame itself. It means the trust tier and the
capability flags **travel with the data**. You can pass a frame through five functions and it
still knows it is Tier T. Provenance that has to be tracked alongside the data in a separate
variable is provenance that will eventually be lost.

Note the fallback order: `cell.meta.get("trust_tier", sp.tier)`. The per-cell resolved tier is
authoritative; the spec's tier is only the default. Reversing these two would silently undo the
XJTU re-tiering.

### `iter_cells(src, dataset_id, limit=None)`

A generator yielding `(CellRef, DataFrame)` pairs, with an optional limit. The `limit` is what
makes development on a 12 GB dataset tolerable — grab three cells, check your feature code,
move on. Being a generator means it never holds more than one cell in memory at a time.

### `assert_attackable(df)` — the enforcement point

```python
def assert_attackable(df) -> None:
    tier = df.attrs.get("trust_tier")
    if tier is TrustTier.CALIBRATION:
        raise PermissionError(
            f"{...} is Tier T (calibration). Injecting attacks here would make "
            "the M4 result circular. Use a Tier F dataset: CALCE_DYNAMIC, "
            "NASA_RANDOM, or XJTU Batch-5."
        )
```

Ten lines, and the most important ten in the repository. Three things it does well:

- **`PermissionError`, not `ValueError`.** The exception type states the nature of the problem:
  this isn't malformed input, it's a forbidden operation.
- **The message explains the *why*,** not just the *what*. Someone hitting this at 2 a.m. six
  months from now learns that the problem is circular reasoning in the security result.
- **It names the fix.** Three specific datasets to use instead. An error that tells you what to
  do next is worth several paragraphs of documentation.

Note that it is a **guard you call**, not an automatic interception. The attack simulator must
call it before corrupting a frame. That is a deliberate, honest limitation — and it is why two
tests exist to pin both directions of the rule.

### `__init__.py` — the front door

22 lines: a usage example in the docstring, a flat re-export, and `__all__`. It means users
write `from battery_loader import load_cell` and never need to know there are five modules
underneath. The three-line example at the top is the fastest possible orientation:

```python
src = DataSource.auto()              # Kaggle, local folder, or Datasets.zip
cells = list_cells(src, "HUST")
df = load_cell(src, cells[0])        # canonical columns, SI units
```

---

## 7. `tests/test_loader.py` — proving the numbers are right

**154 lines, 73 collected tests.** The docstring states the philosophy up front:

> The important ones are not "does it run" but "are the numbers right". Unit errors are the
> failure mode that matters here: they do not raise, they quietly produce a model that is
> wrong.

### The skip-not-fail fixture

```python
@pytest.fixture(scope="session")
def src() -> DataSource:
    try:
        return DataSource.auto()
    except FileNotFoundError as e:
        pytest.skip(str(e))
```

If the 41 GB corpus isn't present, the whole suite **skips rather than fails**. That is what
lets the identical file run on a laptop with data, a laptop without, and CI. `scope="session"`
means the zip is opened once for all 73 tests, not once per test.

### The four parametrised families — 17 runs each

```python
@pytest.mark.parametrize("dataset_id", sorted(DATASETS))
```

Parametrising over `DATASETS` means **a newly registered dataset is automatically covered by
all four families.** You cannot add a dataset and forget to test it.

| Test | What it catches |
|---|---|
| `test_lists_cells` | A glob matching nothing. The message says `check cell_glob` — it names the field to fix. |
| `test_loads_canonical_schema` | Wrong column order, empty frames, a tier that isn't a real `TrustTier` |
| `test_units_are_physically_plausible` | The unit errors that don't raise |
| `test_capabilities_match_reality` | A flag drifting out of sync with the files |

**`test_units_are_physically_plausible` is the most valuable test in the file.** Three gates:

```python
lo, hi = VOLTAGE_RANGE.get(dataset_id, LI_ION_RANGE)   # chemistry-aware!
assert lo <= v.mean() <= hi          # "likely a unit scaling error"
assert i.abs().max() < 500           # "milliamps not converted?"
assert -40 <= t.mean() <= 90         # wrong column, or kelvin as celsius
```

The chemistry-awareness is the subtle part. A single blanket voltage window cannot work across
this corpus:

```python
VOLTAGE_RANGE = {"ZNion": (0.5, 2.2),    # Zn-ion, ~1.4 V nominal
                 "NAion": (1.5, 4.2)}    # Na-ion, ~3.1 V nominal
LI_ION_RANGE = (2.0, 4.5)
```

A generic range wide enough to accept a 1.4 V zinc cell would be too wide to catch a
millivolt error in a lithium cell. Per-chemistry windows keep the test tight where it needs
to be. Every failure message is diagnostic — it names the likely *cause*, not just the failed
comparison.

`test_capabilities_match_reality` checks **one direction only**: if temperature is present, it
must be declared. It does not require that a declared channel is populated in the first cell,
which would be brittle — a single cell might legitimately have a dead sensor.

### The five single tests

**`test_tier_t_is_protected_from_attack_simulation`** and **`test_tier_f_is_attackable`** are a
matched pair: Tier T must raise, Tier F must not. Note the first uses
`pytest.raises(PermissionError, match="circular")` — asserting on the *reason text*, not just
the exception type. Together they pin both directions, so **the quarantine cannot be loosened
without a test going red.**

**`test_xjtu_batch5_is_reclassified_as_field`** also checks both sides: every random-walk cell
is Tier F, *and* every other XJTU cell is still Tier V. A one-sided test would pass if the
override accidentally applied to all of XJTU.

**`test_rwth_units_row_is_dropped`** asserts mean voltage in 2.0–4.5 V over more than 100 rows.
The row count matters — it proves the file loaded properly rather than the test passing on a
handful of rows.

**`test_coulombic_efficiency_matches_lab_value`** is the only test that checks our arithmetic
against a number **someone else computed**. Zn-ion ships `库伦效率/%` next to its charge and
discharge capacities, so:

```python
ours = (dis / chg) * 100.0
assert (ours[mask] - theirs[mask]).abs().median() < 0.5
```

Every other test verifies internal consistency. This one verifies that our *definition of the
feature* matches an independent lab's. It uses the **median** rather than the max, so a few
bad cycles (a `chg` near zero) don't fail the run, and it requires at least 10 comparable
cycles before the assertion means anything.

---

## 8. The partition, traced through the code

The quarantine rule is *"Tier T data must never carry injected attacks"*. It is enforced in
four places, and each one alone would be insufficient:

| Layer | File | What it contributes |
|---|---|---|
| **1 · Type** | `schema.py` | `TrustTier` is an enum — an invalid tier cannot be constructed |
| **2 · Declaration** | `registry.py` | Every one of the 17 specs carries a tier. Not optional; no default. |
| **3 · Resolution** | `loader.py` | The tier is resolved per cell (XJTU) and pinned into `df.attrs`, so it travels with the data |
| **4 · Enforcement** | `loader.py` | `assert_attackable()` raises `PermissionError` on Tier T |
| **5 · Regression** | `test_loader.py` | Two tests pin both directions, so the rule cannot be quietly relaxed |

Follow one dataset all the way through:

```
CALCE_OCV registered with tier=TrustTier.CALIBRATION           registry.py:167
        ↓
list_cells() resolves tier, stores it in CellRef.meta          loader.py:49-58
        ↓
load_cell() copies it into df.attrs["trust_tier"]              loader.py:72-78
        ↓
attack simulator calls assert_attackable(df)                   loader.py:90
        ↓
tier is CALIBRATION  →  PermissionError("...would be circular")
```

And the negative case, `CALCE_DYNAMIC`, follows the identical path with `tier=FIELD` and
returns silently. Same code, same data structures, opposite outcome — which is exactly what
makes the rule trustworthy rather than a comment someone might ignore.

---

## 9. Known gaps and one discrepancy

Stated plainly, because finding these yourself later is worse.

**The adapter count on sheet S0 is off by one.** The diagram says `generic · 11 views`, and
its per-adapter list sums to 16. The code has **12** generic views (HUST, Stanford, Tongji,
XJTU, Farasis, SDU, CALCE_OCV, CALCE_DYNAMIC, Oxford, ZNion, CALB, NASA_RANDOM) plus 5
special ones, summing correctly to 17. The code is right; the sheet's number needs a bump
from 11 to 12.

**`CellRef.group_id` is declared but never populated.** `schema.py:58` defines it with the
comment `# Farasis: split on this, not cell_id`, and both DATASETS.md and sheet D6 state the
rule — but `list_cells()` never sets it. So the Farasis grouping rule is currently documented
and *not* enforced in code. Farasis's group membership lives in
`number_relationship/Sheet1.parquet` (`cell index, group index`), which nothing currently
reads. Until that's wired up, a Farasis split done naively by `cell_id` will leak between
near-identical siblings.

**The splitting rules generally are documentation, not code.** "Split by cell, never by
cycle", "keep both SDU life phases on one side" and the Farasis rule are all stated in
DATASETS.md, and none is enforced by a function. Given how strongly this codebase argues that
the quarantine belongs in code rather than convention, a `make_splits()` helper honouring
`group_id` and the SDU pairing would be the natural next piece.

**`by_tier()` is not exported.** `registry.py:340` defines it, but it's absent from both
`loader.__all__` and `__init__.__all__`, so `from battery_loader import by_tier` fails. It has
to be imported from `battery_loader.registry` directly. A one-line fix whenever it's wanted.

**`assert_attackable` is opt-in.** It only protects code that remembers to call it. Nothing
prevents an attack function from mutating a Tier T frame directly. A stronger design would put
the guard inside the attack simulator's entry point, so there is exactly one door and it is
always locked.

**`_cell_id_for` has four branches that do the same thing.** ISU_ILCC, the
HUST/XJTU/CALB/ZNion group, the Stanford/NASA_RANDOM group and NASA_AGING all return
`parts[-2]`. Correct, but it could collapse to one membership test. Harmless; worth tidying
when that function is next touched.

---

## 10. Recipe: adding a new dataset

For a normal dataset, this is entirely a registry edit — no new code.

1. **Look at the actual files.** Read the real column names off a Parquet file. Do not take
   them from the source paper; every name in `registry.py` was read off disk, and that
   discipline is why the loader works.
2. **Decide the tier.** Ask the DATASETS.md question: *may an attacker reach this data?* If it
   calibrates M1, it's Tier T and it is quarantined. If it stands in for live telemetry, Tier F.
3. **Check whether the dataset needs splitting.** If one dataset holds two roles — like CALCE
   or RWTH — register it twice with different globs, and use `exclude` if the two share a
   folder.
4. **Add the `DatasetSpec`:**
   ```python
   _reg(DatasetSpec(
       dataset_id="NEWLAB",
       tier=TrustTier.VALIDATION,
       capabilities=Capabilities(temperature=True),   # only what you verified
       adapter="generic",
       cell_glob="Datasets/NewLab/*/data.parquet",
       columns={"voltage_V": "V_meas", "current_A": "I_mA", ...},
       scale={"current_A": MA_TO_A},                  # check the units!
       notes="Anything that will bite the next person.",
   ))
   ```
5. **Check the units twice.** This is the failure mode that does not raise.
6. **Add a cell-id rule if needed.** If the parent-directory default is wrong for this layout,
   add a `cell_id_re`, or a branch in `_cell_id_for`.
7. **Run the tests.** All four families pick up the new dataset automatically. If the layout
   is genuinely odd — split files, string numerics, a units row — write a new adapter function
   and register it in `ADAPTERS`.
8. **If it's a new chemistry**, add its voltage window to `VOLTAGE_RANGE` in the test file.
   The lithium default will otherwise reject it, or worse, accept something wrong.

---

*Code as of this revision: `src/battery_loader/` (6 files, 835 lines) and
`tests/test_loader.py` (154 lines, 73 tests). Dataset facts in [DATASETS.md](DATASETS.md);
design rationale in [ARCHITECTURE.md](ARCHITECTURE.md).*
