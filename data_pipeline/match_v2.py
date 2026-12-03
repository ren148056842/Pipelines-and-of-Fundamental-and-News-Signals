import os, re, unicodedata
import pandas as pd
import qlib
from qlib.data import D

basic = pd.read_pickle("data/meta/stock_basic.pkl")
nc = pd.read_pickle("data/meta/namechange.pkl")
news = pd.read_pickle("data/meta/sample_week_news.pkl")
STOP = set(open("data/meta/alias_stop.txt", encoding="utf-8").read().split())
D0 = "20250611"

def norm(s):
    return unicodedata.normalize("NFKC", str(s)).replace(" ", "")
STP = re.compile(r"^(S\*ST|\*ST|SST|ST)")
TMP = re.compile(r"^(XD|XR|DR|[SNC](?=[\u4e00-\u9fa5]))")

def aliases(name):
    n = TMP.sub("", norm(name))
    out = set()
    m = STP.match(n)
    if m:
        base = n[m.end():]
        out |= {"*ST" + base, "ST" + base}
        if len(base) >= 4:
            out.add(base)
        return out
    if len(n) >= 3:
        out.add(n)
    b = re.sub(r"[AB]$", "", n)
    if b != n and len(b) >= 2:
        out.add(b)
    t = re.sub(r"退$", "", n)
    if t != n and len(t) >= 3:
        out.add(t)
    return out

recs = []
for _, r in nc.iterrows():
    for a in aliases(r["name"]):
        recs.append((a, r["ts_code"], r["start_date"], r["end_date"], r["name"]))
miss = set(basic["ts_code"]) - set(nc["ts_code"])
for _, r in basic[basic["ts_code"].isin(miss)].iterrows():
    for a in aliases(r["name"]):
        recs.append((a, r["ts_code"], r["list_date"], None, r["name"]))
al = pd.DataFrame(recs, columns=["alias", "ts_code", "start", "end", "name"])
al["start"] = al["start"].fillna("00000000").astype(str).replace("None", "00000000")
al["end"] = al["end"].fillna("99991231").astype(str).replace("None", "99991231")
al = al.drop_duplicates()
al.to_pickle("data/meta/alias_table_v2.pkl")

v = al[(al["start"] <= D0) & (al["end"] >= D0) & (~al["alias"].isin(STOP))]
own = v.groupby("alias")["ts_code"].nunique()
amb = own[own > 1].index
v = v[~v["alias"].isin(amb)].drop_duplicates("alias")
a2c = v.set_index("alias")["ts_code"].to_dict()
c2n = v.drop_duplicates("ts_code").set_index("ts_code")["name"].to_dict()
print("当日有效别名", len(own), "歧义丢弃", len(amb), "最终使用", len(a2c), flush=True)

pat = re.compile("|".join(map(re.escape, sorted(a2c, key=len, reverse=True))))
LV = {3: "强", 2: "中", 1: "弱"}
rows = []
for _, r in news.iterrows():
    title, body = norm(r["title"] or ""), norm(r["content"] or "")
    hit = {}
    for a in set(pat.findall(body)):
        hit[a2c[a]] = (1, a)
    for a in set(pat.findall(title)):
        hit[a2c[a]] = (2, a)
    m = re.match(r"^(.{2,12}?)[：:]", title)
    if m and m.group(1) in a2c:
        hit[a2c[m.group(1)]] = (3, m.group(1))
    for c, (lv, a) in hit.items():
        rows.append((r["datetime"], c, lv, a, len(hit), title[:45]))
mt = pd.DataFrame(rows, columns=["datetime", "ts_code", "level", "alias", "n_codes", "title"])
mt.to_pickle("data/meta/sample_match_v2.pkl")

n_news = len(news)
for lv in (3, 2, 1):
    k = mt[mt["level"] >= lv].groupby(["datetime", "title"]).ngroups
    print(f"至少一个{LV[lv]}及以上匹配的新闻占比", round(k / n_news, 4))

st = mt.groupby("alias").agg(总次数=("level", "size"), 强=("level", lambda x: (x == 3).sum()),
                             标题=("level", lambda x: (x >= 2).sum()), code=("ts_code", "first"))
st["名称"] = st["code"].map(c2n)
st["强占比"] = (st["强"] / st["总次数"]).round(3)
print("\n出现最多的40个别名(检查是否为普通词):")
print(st.sort_values("总次数", ascending=False).head(40).to_string())

qlib.init(provider_uri="~/.qlib/qlib_data/cn_data", region="cn")
print()
for m in ["csi300", "csi500", "csi1000"]:
    inst = D.list_instruments(D.instruments(m), start_time="2025-06-10", end_time="2025-06-10", as_list=True)
    codes = {f"{c[2:]}.{c[:2]}" for c in inst}
    s = [round(len(codes & set(mt.loc[mt["level"] >= lv, "ts_code"])) / len(codes), 3) for lv in (3, 2, 1)]
    print(m, "一周覆盖率  强:", s[0], " 标题及以上:", s[1], " 任意:", s[2])

print("\n随机抽查40条(级别 | 触发词 | 标题):")
for _, r in mt.sample(40, random_state=1).iterrows():
    print(LV[r["level"]], "|", r["alias"], "|", r["title"])
