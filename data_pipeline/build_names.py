import os, re, time, unicodedata
import pandas as pd
import tushare as ts
import qlib
from qlib.data import D

def mk(tok):
    p = ts.pro_api(os.environ[tok]); p._DataApi__http_url = os.environ.get("TS_HTTP_URL", p._DataApi__http_url); return p
fac, nws = mk("TS_FACTOR_TOKEN"), mk("TS_NEWS_TOKEN")
os.makedirs("data/meta", exist_ok=True)

def retry(fn, **kw):
    err = ""
    for k in range(5):
        try:
            return fn(**kw)
        except Exception as e:
            err = str(e)[:80]; time.sleep(5 * (k + 1))
    print("失败", kw, err, flush=True)
    return pd.DataFrame()

# ---------- 1. 名称与曾用名 ----------
p = "data/meta/stock_basic.pkl"
if os.path.exists(p):
    basic = pd.read_pickle(p)
else:
    basic = pd.concat([retry(fac.stock_basic, list_status=s) for s in "LDP"]).drop_duplicates("ts_code")
    basic.to_pickle(p)
print("股票数", len(basic), flush=True)

p = "data/meta/namechange.pkl"
if os.path.exists(p):
    nc = pd.read_pickle(p)
else:
    rows = []
    for i, c in enumerate(basic["ts_code"]):
        rows.append(retry(fac.namechange, ts_code=c)); time.sleep(0.15)
        if i % 500 == 0:
            print("namechange", i, "/", len(basic), flush=True)
    nc = pd.concat(rows); nc.to_pickle(p)
print("曾用名记录", len(nc), flush=True)

# ---------- 2. 别名 ----------
PRE = re.compile(r"^(S\*ST|\*ST|SST|ST|XD|XR|DR|[SNC](?=[\u4e00-\u9fa5]))")
def aliases(name):
    n = unicodedata.normalize("NFKC", str(name)).replace(" ", "")
    n = PRE.sub("", n)
    out = {n}
    m = re.sub(r"(A|B|退)$", "", n)
    if len(m) >= 2:
        out.add(m)
    return {a for a in out if len(a) >= 2}

recs = []
for _, r in nc.iterrows():
    for a in aliases(r["name"]):
        recs.append((a, r["ts_code"], r["start_date"], r["end_date"]))
for _, r in basic.iterrows():
    for a in aliases(r["name"]):
        recs.append((a, r["ts_code"], r["list_date"], None))
al = pd.DataFrame(recs, columns=["alias", "ts_code", "start", "end"]).drop_duplicates()
al.to_pickle("data/meta/alias_table.pkl")
owners = al.groupby("alias")["ts_code"].nunique()
amb = set(owners[owners > 1].index)
print("别名总数", len(owners), "歧义别名(多只股票共用，已丢弃)", len(amb), "示例", list(amb)[:15], flush=True)
a2c = al[~al["alias"].isin(amb)].drop_duplicates("alias").set_index("alias")["ts_code"].to_dict()

# ---------- 3. 一周样本新闻 ----------
frames = []
for d in pd.date_range("2025-06-09", "2025-06-13"):
    for src in ["sina", "eastmoney", "10jqka", "yuncaijing"]:
        for h in (0, 6, 12, 18):
            s = d + pd.Timedelta(hours=h); e = s + pd.Timedelta(hours=5, minutes=59, seconds=59)
            df = retry(nws.news, src=src, start_date=str(s), end_date=str(e))
            if len(df) >= 1500:
                print("警告: 触及上限", src, s, flush=True)
            df["src"] = src; frames.append(df); time.sleep(0.3)
news = pd.concat(frames)
raw_n = len(news)
news = news.drop_duplicates(subset=["title"])
print("样本新闻 原始", raw_n, "按标题去重后", len(news), flush=True)

# ---------- 4. 匹配 ----------
keys = sorted(a2c, key=len, reverse=True)
pat = re.compile("|".join(map(re.escape, keys)))
text = (news["title"].fillna("") + " " + news["content"].fillna("")).map(lambda s: unicodedata.normalize("NFKC", s))
hits = text.map(lambda s: sorted({a2c[m] for m in pat.findall(s)}))
news["codes"] = hits
k = hits.map(len)
print("至少匹配到1只股票的新闻占比", round((k > 0).mean(), 4))
print("每条新闻匹配股票数分布", k.value_counts().sort_index().head(10).to_dict())

cnt = pd.Series([m for s in text for m in set(pat.findall(s))]).value_counts()
print("出现最多的30个别名(检查是否有常用词误匹配):")
print(cnt.head(30).to_string())

mentioned = set(c for cs in hits for c in cs)
qlib.init(provider_uri="~/.qlib/qlib_data/cn_data", region="cn")
for m in ["csi300", "csi500", "csi1000"]:
    inst = D.list_instruments(D.instruments(m), start_time="2025-06-10", end_time="2025-06-10", as_list=True)
    codes = {f"{c[2:]}.{c[:2]}" for c in inst}
    print(m, "一周内被至少一条新闻提到的成分股比例", round(len(codes & mentioned) / len(codes), 4))

print("匹配示例:")
for _, r in news[k > 0].sample(12, random_state=0).iterrows():
    print(r["datetime"], r["codes"][:5], str(r["title"])[:50])
news.to_pickle("data/meta/sample_week_news.pkl")
