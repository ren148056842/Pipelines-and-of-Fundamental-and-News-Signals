import os, re, glob
import numpy as np
import pandas as pd
import qlib
from qlib.data import D

qlib.init(provider_uri="~/.qlib/qlib_data/cn_data", region="cn")
os.makedirs("data/features", exist_ok=True)
START = pd.Timestamp("2018-10-08")
FOREIGN = re.compile(r"港股|恒指|恒生|H股|美股|纳斯达克|道指|标普|日经|欧股")
LABEL = "Ref($close, -6)/Ref($close, -1) - 1"

# ---------- 读取 ----------
mfiles = sorted(glob.glob("data/news_match/*.pkl"))
print("已匹配月份数", len(mfiles), "(应为 87)", flush=True)
mt = pd.concat([pd.read_pickle(p) for p in mfiles], ignore_index=True)
dd = pd.concat([pd.read_pickle(p) for p in sorted(glob.glob("data/news_dedup/*.pkl"))], ignore_index=True)
sfiles = glob.glob("data/sentiment/*.pkl")
print("情绪文件数", len(sfiles), "(应为 348)", flush=True)
sent = pd.concat([pd.read_pickle(p) for p in sfiles], ignore_index=True).drop_duplicates("key").set_index("key")
dd["key"] = dd["title"].where(dd["title"].str.len() > 0, dd["content"].str[:60])
dd = dd.join(sent[["s_fin", "s_gen"]], on="key")
print("新闻情绪覆盖率", round(dd["s_fin"].notna().mean(), 4), flush=True)
mt = mt.merge(dd[["news_id", "s_fin", "s_gen"]], on="news_id", how="left")

cal = pd.DatetimeIndex(D.calendar(start_time="2009-01-01", end_time="2025-12-29"))
cut = (cal + pd.Timedelta(hours=15)).values
def to_day(t):
    i = np.searchsorted(cut, pd.to_datetime(t).values, side="right")
    out = np.full(len(i), np.datetime64("NaT"), dtype="datetime64[ns]")
    ok = i < len(cal)
    out[ok] = cal.values[i[ok]]
    return out
mt["day"] = to_day(mt["datetime"]); dd["day"] = to_day(dd["datetime"])
mt, dd = mt.dropna(subset=["day"]), dd.dropna(subset=["day"])
caln = cal[cal >= START]

inst = set()
for m in ["csi300", "csi500", "csi1000"]:
    inst |= set(D.list_instruments(D.instruments(m), start_time="2009-01-01", end_time="2025-12-29", as_list=True))
inst = sorted(inst)
q2t = {c: f"{c[2:]}.{c[:2]}" for c in inst}
our = [q2t[c] for c in inst]
codes = sorted(set(mt["ts_code"]) | set(our))
ind = pd.read_pickle("data/meta/stock_basic.pkl").set_index("ts_code")["industry"]
indser = ind.reindex(codes).fillna("未知")
print("股票池并集", len(inst), "全部A股代码", len(codes), flush=True)

# ---------- 工具函数 ----------
mt["w"] = np.where(mt["level"] == 3, 1.0, 1.0 / mt["n_codes"])
for s in ("fin", "gen"):
    mt[f"ws_{s}"] = mt["w"] * mt[f"s_{s}"].fillna(0.0)
    mt[f"wd_{s}"] = mt["w"] * mt[f"s_{s}"].notna()

def wide(df, val):
    s = df.groupby(["day", "ts_code"])[val].sum().unstack()
    return s.reindex(index=caln, columns=codes).fillna(0.0)
def roll(x, w):
    return x.rolling(w, min_periods=1).sum()
def abn(x):
    return np.log1p(roll(x, 5)) - np.log1p(roll(x, 60) / 12)
def peer(x):
    tot = x.T.groupby(indser).sum().T
    full = tot[indser.values]; full.columns = codes
    out = full - x
    out.loc[:, (indser == "未知").values] = 0.0
    return out
def ratio(num, den, w):
    n, d = roll(num, w), roll(den, w)
    return (n / d.where(d > 0)).fillna(0.0)

evt = mt[mt["ntype"] == "事件"]
evt2 = evt[evt["level"] >= 2]
ann = evt[evt["level"] == 3]
mkt = mt[mt["ntype"] == "行情"]

# ---------- 个股与同伴特征 ----------
base = {
    "evt_strong": wide(ann.assign(v=1.0), "v"),
    "evt_title": wide(evt2, "w"),
    "mkt": wide(mkt, "w"),
    "any": wide(mt, "w"),
}
F = {}
for k, x in base.items():
    for w in (1, 5, 20):
        F[f"s_{k}_{w}"] = np.log1p(roll(x, w))
F["s_src_5"] = np.log1p(roll(wide(mt.assign(v=mt["src_count"] * mt["w"]), "v"), 5))
F["s_any_abn"] = abn(base["any"])
pos = np.arange(len(caln))[:, None] * np.ones((1, len(codes)))
last = pd.DataFrame(np.where(base["any"].values > 0, pos, np.nan)).ffill().values
F["s_days_since"] = pd.DataFrame(np.where(np.isnan(last), 60, np.minimum(pos - last, 60)) / 60,
                                 index=caln, columns=codes)

en, ed = wide(evt2, "ws_fin"), wide(evt2, "wd_fin")
F["s_evtsent_5"] = ratio(en, ed, 5)
F["s_evtsent_20"] = ratio(en, ed, 20)
F["s_annsent_5"] = ratio(wide(ann, "ws_fin"), wide(ann, "wd_fin"), 5)
F["s_mktsent_5"] = ratio(wide(mkt, "ws_fin"), wide(mkt, "wd_fin"), 5)
F["s_evtsent_gen_5"] = ratio(wide(evt2, "ws_gen"), wide(evt2, "wd_gen"), 5)

for k in ("evt_title", "mkt", "any"):
    F[f"p_{k}_5"] = np.log1p(roll(peer(base[k]), 5))
F["p_any_abn"] = abn(peer(base["any"]))
F["p_evtsent_5"] = ratio(peer(en), peer(ed), 5)

idx = pd.MultiIndex.from_product([caln, inst], names=["datetime", "instrument"])
feat = pd.DataFrame({k: v[our].values.astype("float32").ravel() for k, v in F.items()}, index=idx)
feat.to_pickle("data/features/news_stock.pkl")
print("个股特征", feat.shape, list(feat.columns), flush=True)

# ---------- 市场级 ----------
dd["foreign"] = dd["title"].str.contains(FOREIGN)
dd["matched"] = dd["news_id"].isin(set(mt["news_id"]))
dd["is_mkt"] = dd["ntype"] == "行情"
dd["neg"] = (dd["s_fin"] < -0.5).where(dd["s_fin"].notna())
g = dd.groupby("day")
M = pd.DataFrame({"tot": g.size(), "mkt": g["is_mkt"].mean(), "foreign": g["foreign"].mean(),
                  "matched": g["matched"].mean(), "src": g["src_count"].mean(),
                  "sent": g["s_fin"].mean(), "sent_gen": g["s_gen"].mean(), "neg": g["neg"].mean(),
                  "sent_dom": dd[~dd["foreign"]].groupby("day")["s_fin"].mean(),
                  "sent_for": dd[dd["foreign"]].groupby("day")["s_fin"].mean()}).reindex(caln)
M["tot"] = M["tot"].fillna(0); M = M.ffill()
mk = pd.DataFrame(index=caln)
mk["m_tot_1"] = np.log1p(M["tot"])
mk["m_tot_abn"] = np.log1p(M["tot"].rolling(5, 1).sum()) - np.log1p(M["tot"].rolling(60, 1).sum() / 12)
for c in ("mkt", "foreign", "matched", "src", "sent", "sent_gen", "neg", "sent_dom", "sent_for"):
    mk[f"m_{c}_5"] = M[c].rolling(5, 1).mean()
mk["m_sent_1"] = M["sent"]
mk.index.name = "datetime"
mk.astype("float32").to_pickle("data/features/news_market.pkl")
print("市场特征", mk.shape, list(mk.columns), flush=True)

# ---------- 检查（只用 2019-2023） ----------
for m in ["csi300", "csi500", "csi1000"]:
    lab = D.features(D.instruments(m), [LABEL], start_time="2019-01-01", end_time="2023-12-10")
    lab.columns = ["y"]
    j = lab.swaplevel().sort_index().join(feat, how="left")
    cov = (j["s_any_5"] > 0).groupby(j.index.get_level_values("datetime").year).mean().round(3)
    print(f"\n{m} 近5日有个股新闻的股票占比(按年):", cov.to_dict(), flush=True)
    res = {}
    for c in feat.columns:
        x = j[[c, "y"]].dropna()
        gg = x.groupby(level="datetime")
        x = x.assign(rc=gg[c].rank(pct=True), ry=gg["y"].rank(pct=True))
        ric = x.groupby(level="datetime").apply(lambda z: z["rc"].corr(z["ry"]))
        yr = ric.index.year
        res[c] = {"RankIC_2019_21": ric[yr <= 2021].mean(), "RankIC_2022_23": ric[yr >= 2022].mean(),
                  "ICIR_all": ric.mean() / ric.std()}
    print(pd.DataFrame(res).T.round(4).to_string(), flush=True)

print("\n===== 市场特征与未来5日指数收益的秩相关(2019-2023) =====")
fut = D.features(["SH000300", "SH000905", "SH000852"], [LABEL], start_time="2019-01-01", end_time="2023-12-10")
fut = fut.iloc[:, 0].unstack(level="instrument")
fut.columns = ["沪深300", "中证500", "中证1000"]
jm = fut.join(mk, how="inner")
print(jm.corr(method="spearman").loc[mk.columns, fut.columns].round(3).to_string())
