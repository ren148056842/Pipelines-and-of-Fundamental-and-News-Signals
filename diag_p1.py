"""Paper-1 diagnostics on test-period predictions (2024-2025).

Outputs (results_p1/diag/):
  daily_ic.pkl        DataFrame [date x key]  daily RankIC       (for Newey-West tests)
  daily_ic_sn.pkl     DataFrame [date x key]  size-neutral daily RankIC
  daily_size.pkl      DataFrame [date x key]  daily rank-corr(score, log mcap)
  diag_expo.csv       one row per prediction file: mean RankIC, size-neutral RankIC,
                      exposures (rank corr with size / past returns / liquidity / turnover / news),
                      top-50 characteristics, top-50 and decile spread returns
Usage:
  python diag_p1.py                 # all prediction files
  python diag_p1.py csi1000         # one market only
  python diag_p1.py --trunc         # truncated universe (start_time=2024), for the L1 comparison
"""
import glob, os, re, sys, time
import numpy as np, pandas as pd
import qlib
from qlib.data import D

qlib.init(provider_uri="~/.qlib/qlib_data/cn_data", region="cn")
OUT = "results_p1/diag" + ("_trunc" if "--trunc" in sys.argv else ""); os.makedirs(OUT, exist_ok=True)
START, END = "2024-01-01", "2025-12-31"
LOAD_START = "2005-01-01"
TRUNC = "--trunc" in sys.argv
MARKETS = [a for a in sys.argv[1:] if not a.startswith("--")] or ["csi300", "csi500", "csi1000"]
EXTRA_COLS = ["f_lncmv", "f_turn", "s_any_5", "p_any_5", "s_evt_title_5"]


def to_dt_inst(obj):
    """Return a Series indexed by (datetime, instrument)."""
    if isinstance(obj, pd.DataFrame):
        col = "score" if "score" in obj.columns else obj.columns[0]
        obj = obj[col]
    s = obj.astype("float64")
    names = list(s.index.names)
    if names[0] != "datetime" and "datetime" in names:
        s = s.swaplevel().sort_index()
    elif names[0] is None:  # unnamed: guess by dtype
        if not np.issubdtype(np.asarray(s.index.get_level_values(0)).dtype, np.datetime64):
            s = s.swaplevel()
    s.index = s.index.set_names(["datetime", "instrument"])
    s.index = s.index.set_levels(pd.to_datetime(s.index.levels[0]), level=0)
    return s.sort_index()


def center_rank(x):
    r = x.groupby(level=0).rank(pct=True)
    return r - r.groupby(level=0).transform("mean")


def daily_corr(a, b):
    """Daily Pearson corr of two already-centred series (aligned, no NaN)."""
    m = pd.concat([a, b], axis=1, join="inner").dropna()
    m.columns = ["a", "b"]
    g = m.groupby(level=0)
    m["a"] = m["a"] - g["a"].transform("mean"); m["b"] = m["b"] - g["b"].transform("mean")
    g = m.groupby(level=0)
    num = (m["a"] * m["b"]).groupby(level=0).sum()
    den = np.sqrt((m["a"] ** 2).groupby(level=0).sum() * (m["b"] ** 2).groupby(level=0).sum())
    return (num / den).replace([np.inf, -np.inf], np.nan)


def market_panel(mk):
    fields = ["Ref($close, -6)/Ref($close, -1) - 1", "$close/Ref($close, 5) - 1",
              "$close/Ref($close, 20) - 1", "Mean($close*$volume, 20)"]
    # NOTE: start_time must precede all constituent entry dates, otherwise qlib drops
    # long-standing index members (issue L1). Load from 2005 and slice afterwards.
    df = D.features(D.instruments(mk), fields, start_time=LOAD_START, end_time=END)
    df.columns = ["label", "ret5", "ret20", "liq20"]
    df = df.swaplevel().sort_index() if df.index.names[0] != "datetime" else df.sort_index()
    df.index = df.index.set_names(["datetime", "instrument"])
    df = df[df.index.get_level_values(0) >= pd.Timestamp(START)]
    if TRUNC:  # reproduce the truncated universe for the L1 comparison
        tr = D.features(D.instruments(mk), ["$close"], start_time=START, end_time=END)
        tr = tr.swaplevel() if tr.index.names[0] != "datetime" else tr
        df = df[df.index.isin(tr.index)]
    n = df.groupby(level=0).size()
    print(f"[{mk}] stocks per day: mean {n.mean():.0f}, min {n.min()}, max {n.max()}", flush=True)
    ex = pd.read_pickle("data/features/plugin_extra.pkl")
    if ex.index.names[0] != "datetime":
        ex = ex.swaplevel()
    ex.index = ex.index.set_names(["datetime", "instrument"])
    ex = ex[[c for c in EXTRA_COLS if c in ex.columns]]
    df = df.join(ex, how="left")
    df = df[df["label"].notna()]
    return df


def find_files(mk):
    fs = sorted(glob.glob(f"results_p1/preds/{mk}_*_test.pkl"))
    fs += sorted(glob.glob(f"results/preds/*{mk}*master*")) + sorted(glob.glob(f"results/preds/*{mk}*MASTER*"))
    return fs


def key_of(path, mk):
    b = os.path.basename(path).replace(".pkl", "")
    m = re.match(rf"^{mk}_(.+?)_(base|fac_news|fac|news)_(s\d+)_test$", b)
    if m:
        return f"{mk}|{m.group(1)}|{m.group(2)}|{m.group(3)}"
    sd = re.search(r"s(?:eed)?_?(\d+)", b)
    return f"{mk}|MASTER|base|s{sd.group(1) if sd else 0}"


rows, ic_all, icsn_all, size_all = [], {}, {}, {}
for mk in MARKETS:
    t0 = time.time()
    P = market_panel(mk)
    lab_r = center_rank(P["label"])
    expo_vars = {c: center_rank(P[c].dropna()) for c in ["ret5", "ret20", "liq20"] + [c for c in EXTRA_COLS if c in P]}
    size = expo_vars.get("f_lncmv")
    files = find_files(mk)
    print(f"[{mk}] panel {P.shape}, {len(files)} prediction files", flush=True)
    for f in files:
        key = key_of(f, mk)
        try:
            s = to_dt_inst(pd.read_pickle(f)).reindex(P.index).dropna()
            if len(s) == 0:
                print("  no overlap:", f); continue
            sr = center_rank(s)
            ic = daily_corr(sr, lab_r)
            r = {"key": key, "market": mk, "model": key.split("|")[1], "feat": key.split("|")[2],
                 "seed": key.split("|")[3], "n_days": int(ic.notna().sum()),
                 "RankIC": ic.mean(), "RankIC_t": ic.mean() / ic.std() * np.sqrt(ic.notna().sum())}
            ic_all[key] = ic
            if size is not None:
                m = pd.concat([sr, size], axis=1, join="inner").dropna(); m.columns = ["s", "z"]
                beta = (m.s * m.z).groupby(level=0).sum() / (m.z ** 2).groupby(level=0).sum()
                resid = m.s - m.z * beta.reindex(m.index.get_level_values(0)).values
                icsn = daily_corr(center_rank(resid), lab_r)
                icsn_all[key] = icsn; r["RankIC_sizeneutral"] = icsn.mean()
                size_all[key] = daily_corr(sr, size)
            for c, x in expo_vars.items():
                r[f"expo_{c}"] = daily_corr(sr, x).mean()
            # top-50 characteristics and spread returns
            pct = s.groupby(level=0).rank(ascending=False)
            top = P.loc[pct[pct <= 50].index]
            for c in ["ret5", "ret20", "liq20"] + [c for c in EXTRA_COLS if c in P]:
                pr = P[c].groupby(level=0).rank(pct=True)
                r[f"top50_pct_{c}"] = pr.reindex(top.index).groupby(level=0).mean().mean()
            mean_all = P["label"].groupby(level=0).mean()
            r["top50_excess_5d"] = (top["label"].groupby(level=0).mean() - mean_all).mean()
            q = s.groupby(level=0).rank(pct=True)
            lab = P["label"].reindex(q.index)
            r["decile_spread_5d"] = (lab[q > 0.9].groupby(level=0).mean() - lab[q <= 0.1].groupby(level=0).mean()).mean()
            rows.append(r)
            print(f"  {key:45s} RankIC {r['RankIC']:.4f}  SN {r.get('RankIC_sizeneutral', np.nan):.4f}  "
                  f"size {r.get('expo_f_lncmv', np.nan):+.3f}", flush=True)
        except Exception as e:
            print("  FAILED", f, repr(e)[:200], flush=True)
    print(f"[{mk}] done in {(time.time()-t0)/60:.1f} min", flush=True)

pd.DataFrame(rows).to_csv(f"{OUT}/diag_expo.csv", index=False)
pd.DataFrame(ic_all).to_pickle(f"{OUT}/daily_ic.pkl")
pd.DataFrame(icsn_all).to_pickle(f"{OUT}/daily_ic_sn.pkl")
pd.DataFrame(size_all).to_pickle(f"{OUT}/daily_size.pkl")
print("saved to", OUT)
