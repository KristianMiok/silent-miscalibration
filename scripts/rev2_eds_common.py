"""EDS-2026-0083.R1 -> R2: helpers shared by the rerun scripts (rev2_eds_rerun_*.py).

Everything that touches a model goes through the submission's own functions
(scripts/run_protocol_b.py: fit_one_algorithm; sdm-robustness v1.0: contaminate_presence_set,
assign_basin_folds, clean_predictors, build_model), so the reruns differ from the R1 analysis
only in the one thing each of them changes.

Record-level intermediates go to data/rev2_eds/ (local, git-ignored); aggregates to
reports/rev2_eds/.
"""
import importlib.util
import json
import os
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))
MASTER = Path(os.environ.get("TS_MASTER_CSV") or
              REPO.parent / "sdm-robustness/data/raw/combined_data_true_master.csv")
WORK = REPO / "data/rev2_eds"
OUT = REPO / "reports/rev2_eds"
R1 = REPO / "reports/rev_eds"
ALGOS = ["glm", "gam", "random_forest", "xgboost"]
LEVELS = [3, 10, 20]
MAIN_TRACKS = ["local_only", "combined"]
N_SPLITS, LOOO_THRESHOLD = 5, 15
VIF_THRESHOLD, VIF_MAX_KEEP = 10.0, 12
SNAP_MAX_M = 200
EPS = 1e-6


def load_runner():
    spec = importlib.util.spec_from_file_location("run_protocol_b", REPO / "scripts/run_protocol_b.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class Budget:
    """Stop starting new work after `seconds` (0 = no limit); finished units are kept on disk."""

    def __init__(self, seconds):
        self.t0, self.seconds = time.time(), float(seconds or 0)

    def left(self):
        return self.seconds == 0 or (time.time() - self.t0) < self.seconds


def edir_of(entity):
    from trustworthy_sdm.analysis import ENTITY_NAME_TO_DIR
    return ENTITY_NAME_TO_DIR[entity]


def entity_inputs(entity):
    """Benchmark set, low-accuracy pool, the pool restricted to snapping <= 200 m, and the domain.

    Cached per unit in data/rev2_eds/inputs/. The restricted pool is built exactly as the
    full pool of sdm-robustness v1.0 (_prepare_entity_data), with the distance filter of the
    benchmark set added before deduplication per sub-catchment.
    """
    cache = WORK / "inputs" / f"{edir_of(entity)}.pkl"
    if cache.exists():
        with open(cache, "rb") as f:
            return pickle.load(f)
    import contextlib

    from sdm_robustness.execution import runner as up
    from trustworthy_sdm.regen import _load_master_cached, assemble_inputs
    inp = assemble_inputs(entity=entity, track="combined", axis="lowacc", master_csv=MASTER)
    master = _load_master_cached(MASTER)
    with contextlib.chdir(Path(up.__file__).resolve().parents[3]):
        row = up.get_panel_entity(entity)
    treatment = str(row.get("treatment", "")).lower() if "treatment" in row.index else ""
    base = master[master["Crayfish_scientific_name"] == up._species_from_entity_name(entity)]
    if treatment == "native_only":
        base = base[base["Status"].isin(up.NATIVE_VALUES)]
    elif treatment == "alien_only":
        base = base[base["Status"].isin(up.ALIEN_VALUES)]
    low = base[~up._is_high_accuracy(base["Accuracy"])]
    full = up._dedup_by_subc(low.copy())
    assert len(full) == len(inp.contamination_pool) and set(full["subc_id"]) == set(inp.contamination_pool["subc_id"])
    pool200 = up._dedup_by_subc(low[low["distance_m"] <= SNAP_MAX_M].copy())
    d = {"benchmark": inp.benchmark, "pool": inp.contamination_pool, "pool200": pool200,
         "acc": inp.accessible_area,
         "counts": {"low_records": int(len(low)), "low_records_le200": int((low["distance_m"] <= SNAP_MAX_M).sum()),
                    "pool": int(len(full)), "pool200": int(len(pool200)), "benchmark": int(len(inp.benchmark)),
                    "domain": int(len(inp.accessible_area))}}
    cache.parent.mkdir(parents=True, exist_ok=True)
    with open(cache, "wb") as f:
        pickle.dump(d, f, protocol=pickle.HIGHEST_PROTOCOL)
    return d


SUSPECT_BATCHES = ("WH", "WI", "WJ", "WK")


def entity_inputs_clean_batches(entity):
    """As entity_inputs, built only from records outside the WoCID batches WH-WK.

    In those batches 6-32% of the records carry a sub-catchment ID whose other records lie more
    than 5 km away (rev2_eds_id_audit.py); in every other batch at most 1% do. The benchmark set,
    the low-accuracy pool and the modelling domain are rebuilt from the remaining records with
    the rules of sdm-robustness v1.0.
    """
    cache = WORK / "inputs_clean_batches" / f"{edir_of(entity)}.pkl"
    if cache.exists():
        with open(cache, "rb") as f:
            return pickle.load(f)
    import contextlib

    from sdm_robustness.execution import runner as up
    from sdm_robustness.pipeline.core import prepare_accessible_area
    from trustworthy_sdm.regen import _load_master_cached
    master = _load_master_cached(MASTER)
    master = master[~master["WoCID"].astype(str).str[:2].isin(SUSPECT_BATCHES)]
    with contextlib.chdir(Path(up.__file__).resolve().parents[3]):
        row = up.get_panel_entity(entity)
    treatment = str(row.get("treatment", "")).lower() if "treatment" in row.index else ""
    base = master[master["Crayfish_scientific_name"] == up._species_from_entity_name(entity)]
    if treatment == "native_only":
        base = base[base["Status"].isin(up.NATIVE_VALUES)]
    elif treatment == "alien_only":
        base = base[base["Status"].isin(up.ALIEN_VALUES)]
    high = up._is_high_accuracy(base["Accuracy"])
    bench = up._dedup_by_subc(base[high & (base["distance_m"] <= SNAP_MAX_M)].copy())
    pool = up._dedup_by_subc(base[~high].copy())
    acc = prepare_accessible_area(master, bench)
    d = {"benchmark": bench, "pool": pool, "acc": acc,
         "counts": {"benchmark": int(len(bench)), "pool": int(len(pool)), "domain": int(len(acc)),
                    "basins": int(bench["basin_id"].nunique())}}
    cache.parent.mkdir(parents=True, exist_ok=True)
    with open(cache, "wb") as f:
        pickle.dump(d, f, protocol=pickle.HIGHEST_PROTOCOL)
    return d


def entity_inputs_table(entity, master_csv, tag):
    """Benchmark set, low-accuracy pool and domain of a unit built from another master table
    (for instance the re-aligned one) with the rules of sdm-robustness v1.0. Cached per tag."""
    cache = WORK / f"inputs_{tag}" / f"{edir_of(entity)}.pkl"
    if cache.exists():
        with open(cache, "rb") as f:
            return pickle.load(f)
    import contextlib

    from sdm_robustness.execution import runner as up
    from sdm_robustness.pipeline.core import prepare_accessible_area
    from trustworthy_sdm.regen import _load_master_cached
    master = _load_master_cached(Path(master_csv))
    with contextlib.chdir(Path(up.__file__).resolve().parents[3]):
        row = up.get_panel_entity(entity)
    treatment = str(row.get("treatment", "")).lower() if "treatment" in row.index else ""
    base = master[master["Crayfish_scientific_name"] == up._species_from_entity_name(entity)]
    if treatment == "native_only":
        base = base[base["Status"].isin(up.NATIVE_VALUES)]
    elif treatment == "alien_only":
        base = base[base["Status"].isin(up.ALIEN_VALUES)]
    high = up._is_high_accuracy(base["Accuracy"])
    bench = up._dedup_by_subc(base[high & (base["distance_m"] <= SNAP_MAX_M)].copy())
    pool = up._dedup_by_subc(base[~high].copy())
    acc = prepare_accessible_area(master, bench)
    d = {"benchmark": bench, "pool": pool, "acc": acc}
    cache.parent.mkdir(parents=True, exist_ok=True)
    with open(cache, "wb") as f:
        pickle.dump(d, f, protocol=pickle.HIGHEST_PROTOCOL)
    return d


def predictor_sets(rpb, bench, entity, track):
    """(frozen 12-predictor set of the GLM and GAM, full screened track) as in the submission."""
    from sdm_robustness.pipeline.core import clean_predictors, get_track_columns
    with open(REPO / "data/protocol_b_predictor_sets.json") as f:
        reduced = json.load(f)[f"{entity}|||{track}"]["predictors"]
    full = clean_predictors(bench, get_track_columns(bench, track), missing_threshold_pct=rpb.MISSING_THRESHOLD_PCT)
    return reduced, full


def contaminated_presences(rpb, bench, pool, level):
    """contaminate_presence_set of v1.0 plus a role column (the contaminants are the last k rows)."""
    from sdm_robustness.pipeline.core import contaminate_presence_set
    if level == 0:
        return bench.reset_index(drop=True).assign(role="kept")
    pres = contaminate_presence_set(benchmark=bench, contamination_pool=pool, level_pct=level,
                                    seed=rpb.SEED).reset_index(drop=True)
    k = int(round(len(bench) * level / 100.0))
    pres["role"] = ["kept"] * (len(pres) - k) + ["contaminant"] * k
    return pres


def null_presences(rpb, bench, level):
    """The null of R1 (rev_eds_item3_null_directional.py): same retained records, the replaced
    ones duplicated from the retained high-accuracy records."""
    n_replace = int(round(len(bench) * level / 100.0))
    kept = bench.sample(n=len(bench) - n_replace, replace=False, random_state=rpb.SEED).copy()
    dup = kept.sample(n=n_replace, replace=True, random_state=rpb.SEED + 1).copy()
    return pd.concat([kept, dup], ignore_index=True)


def fit_members(rpb, bench, acc, pres, reduced_cols, full_cols):
    """The four members fitted once on `pres` against the shared background; predictions over
    the domain (consensus_surfaces_for_cell with a given presence set)."""
    out = {}
    for algo in rpb.CONSENSUS_ORDER:
        cols = reduced_cols if algo in {"glm", "gam"} else full_cols
        med = bench[cols].median(numeric_only=True)
        pres_x = pres[cols].fillna(med)
        n_neg = min(int(round(len(pres_x) * rpb.PA_RATIO)), len(acc))
        neg = acc.sample(n=n_neg, replace=False, random_state=rpb.SEED)
        x_train = pd.concat([pres_x, neg[cols].fillna(med)], axis=0)
        y_train = np.array([1] * len(pres_x) + [0] * n_neg)
        pred = rpb.fit_one_algorithm(algo, x_train, y_train, acc[cols].fillna(med), rpb.SEED)
        out[algo] = np.clip(pred, 0, 1)
    return pd.DataFrame(out, index=acc["subc_id"].values)[ALGOS]


def vif_select(X, y):
    from trustworthy_sdm.protocol_b import reduce_predictors_vif
    return reduce_predictors_vif(X, y, vif_threshold=VIF_THRESHOLD, max_keep=VIF_MAX_KEEP)


def cv_oof(rpb, bench, acc, pres, reduced_cols, full_cols, nested=True):
    """Basin-blocked 5-fold cross-validation as in rev_eds_protocol_b_cv.cv_cell.

    Returns the out-of-fold predictions of the four members (GLM and GAM on the frozen
    predictor set, as in R1) and, if `nested`, of a GLM and a GAM whose 12 predictors are
    selected by the same VIF procedure on the training folds only (columns glm_nested,
    gam_nested), with the sets chosen per fold.
    """
    from sdm_robustness.pipeline.core import assign_basin_folds
    fold_map = assign_basin_folds(pres["basin_id"], n_splits=N_SPLITS, looo_threshold=LOOO_THRESHOLD)
    pres = pres.copy()
    pres["fold"] = pres["basin_id"].astype(str).map(fold_map)
    n_neg = min(int(round(len(pres) * rpb.PA_RATIO)), len(acc))
    med_full = bench[full_cols].median(numeric_only=True)
    oof, chosen = [], {}
    for fold in sorted(pres["fold"].dropna().unique().tolist()):
        p_tr, p_te = pres[pres["fold"] != fold], pres[pres["fold"] == fold]
        if p_tr.empty or p_te.empty:
            continue
        neg = acc.sample(n=n_neg, replace=False, random_state=rpb.SEED + int(fold)).copy()
        neg["fold"] = neg["basin_id"].astype(str).map(fold_map).fillna(0).astype(int)
        n_tr, n_te = neg[neg["fold"] != fold], neg[neg["fold"] == fold]
        y_tr = np.r_[np.ones(len(p_tr)), np.zeros(len(n_tr))].astype(int)
        y_te = np.r_[np.ones(len(p_te)), np.zeros(len(n_te))].astype(int)
        if len(np.unique(y_tr)) < 2 or len(np.unique(y_te)) < 2:
            continue
        te = pd.concat([p_te[["subc_id", "basin_id", "role"]],
                        n_te[["subc_id", "basin_id"]].assign(role="background")], ignore_index=True)
        te["fold"], te["y"] = int(fold), y_te
        for algo in rpb.CONSENSUS_ORDER:
            cols = reduced_cols if algo in {"glm", "gam"} else full_cols
            med = bench[cols].median(numeric_only=True)
            x_tr = pd.concat([p_tr[cols].fillna(med), n_tr[cols].fillna(med)], axis=0)
            x_te = pd.concat([p_te[cols].fillna(med), n_te[cols].fillna(med)], axis=0)
            te[algo] = np.clip(rpb.fit_one_algorithm(algo, x_tr, y_tr, x_te, rpb.SEED), 0, 1)
        if nested:
            xf_tr = pd.concat([p_tr[full_cols].fillna(med_full), n_tr[full_cols].fillna(med_full)], axis=0)
            xf_te = pd.concat([p_te[full_cols].fillna(med_full), n_te[full_cols].fillna(med_full)], axis=0)
            sel = vif_select(xf_tr.reset_index(drop=True), y_tr)
            chosen[int(fold)] = sel
            for algo in ("glm", "gam"):
                te[f"{algo}_nested"] = np.clip(rpb.fit_one_algorithm(algo, xf_tr[sel], y_tr, xf_te[sel], rpb.SEED), 0, 1)
        oof.append(te)
    return pd.concat(oof, ignore_index=True), chosen


def logit(p):
    p = np.clip(np.asarray(p, dtype=float), EPS, 1 - EPS)
    return np.log(p / (1 - p))


def platt_map(p, y):
    """Platt scaling as in R1: an unpenalised logistic regression of the label on the logit."""
    lr = LogisticRegression(penalty=None, max_iter=1000).fit(logit(p).reshape(-1, 1), y)
    a, b = float(lr.intercept_[0]), float(lr.coef_[0, 0])
    return lambda q: 1.0 / (1.0 + np.exp(-(a + b * logit(q))))


def cell_name(entity, track, level):
    return f"{edir_of(entity)}__consensus__{track}__{'benchmark' if level == 0 else 'lowacc'}__L{level}"
