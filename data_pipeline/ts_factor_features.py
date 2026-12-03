import glob
import numpy as np
import pandas as pd
import qlib
from qlib.data import D

qlib.init(provider_uri="~/.qlib/qlib_data/cn_data", region="cn")
LABEL = "Ref($close, -6)/Ref($close, -1) - 1"

def load(api, cols):
    out = []
    for f in sorted(glob.glob(f"data/tushare/{api}/*.pkl")):
        df = pd.read_pickle(f)
        if len(df) and set(cols) <= set(df.columns):
            out.append(df[["ts_code", "trade_date"] + cols])
    df = pd.concat(out, ignore_index=True)
    df["instrument"] = df["ts_code"].str[-2:] + df["ts_code"].str[:6]
    df["datetime"] = pd.to_datetime(df["trade_date"])
    print(api, "文件数", len(out), "行数", len(df), flush=True)
    return df

cal = pd.DatetimeIndex(D.calendar(start_time="2009-01-01", end_time="2025-12-29"))
inst = set()
for m in ["csi300", "csi500", "csi1000"]:
    inst |= set(D.list_instruments(D.instruments(m), start_time="2009-01-01", end_time="2025-12-29", as_list=True))
inst = sorted(inst)

def wide(df, col):
    return df.pivot_table(index="datetime", columns="instrument", values=col, aggfunc="last").reindex(index=cal, columns=inst)

db = load("daily_basic", ["turnover_rate_f", "volume_ratio", "pe_ttm", "pb", "ps_ttm", "dv_ttm", "total_mv", "circ_mv"])
mf = load("moneyflow", ["buy_sm_amount", "sell_sm_amount", "buy_md_amount", "sell_md_amount",
                        "buy_lg_amount", "sell_lg_amount", "buy_elg_amount", "sell_elg_amount"])

F = {}
inv = lambda x: 1.0 / x.where(x > 0)
F["f_ep"] = inv(wide(db, "pe_ttm"))
F["f_bp"] = inv(wide(db, "pb"))
F["f_sp"] = inv(wide(db, "ps_ttm"))
F["f_dv"] = wide(db, "dv_ttm").fillna(0.0)
F["f_lncmv"] = np.log(wide(db, "circ_mv"))
F["f_lntmv"] = np.log(wide(db, "total_mv"))
turn = wide(db, "turnover_rate_f")
F["f_turn"] = np.log1p(turn)
F["f_turn_rel20"] = turn / turn.rolling(20, min_periods=5).mean()
F["f_vr"] = wide(db, "volume_ratio")

amt = {c: wide(mf, c) for c in mf.columns if c.endswith("_amount")}
tot = sum(amt.values()).where(lambda x: x > 0)
big = (amt["buy_lg_amount"] + amt["buy_elg_amount"] - amt["sell_lg_amount"] - amt["sell_elg_amount"]) / tot
small = (amt["buy_sm_amount"] - amt["sell_sm_amount"]) / tot
for w in (5, 20):
    F[f"f_bignet_{w}"] = big.rolling(w, min_periods=2).mean()
    F[f"f_smallnet_{w}"] = small.rolling(w, min_periods=2).mean()

idx = pd.MultiIndex.from_product([cal, inst], names=["datetime", "instrument"])
feat = pd.DataFrame({k: v.values.astype("float32").ravel() for k, v in F.items()}, index=idx)
feat = feat.replace([np.inf, -np.inf], np.nan)
feat.to_pickle("data/features/ts_factor.pkl")
print("因子特征", feat.shape, "缺失率:", feat.isna().mean().round(3).to_dict(), flush=True)

for m in ["csi300", "csi500", "csi1000"]:
    lab = D.features(D.instruments(m), [LABEL], start_time="2010-01-01", end_time="2023-12-10")
    lab.columns = ["y"]
    j = lab.swaplevel().sort_index().join(feat, how="left")
    res = {}
    for c in feat.columns:
        x = j[[c, "y"]].dropna()
        g = x.groupby(level="datetime")
        x = x.assign(rc=g[c].rank(pct=True), ry=g["y"].rank(pct=True))
        ric = x.groupby(level="datetime").apply(lambda z: z["rc"].corr(z["ry"]))
        yr = ric.index.year
        res[c] = {"RankIC_2010_21": ric[yr <= 2021].mean(), "RankIC_2022_23": ric[yr >= 2022].mean(),
                  "ICIR_all": ric.mean() / ric.std()}
    print(f"\n===== {m} 单因子 RankIC(仅训练+验证期) =====")
    print(pd.DataFrame(res).T.round(4).to_string(), flush=True)
