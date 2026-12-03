import os, re, sys, glob, unicodedata
import numpy as np
import pandas as pd

SRCS = ["sina", "eastmoney", "10jqka", "yuncaijing"]
al = pd.read_pickle("data/meta/alias_table_v2.pkl")
STOP = set(open("data/meta/alias_stop.txt", encoding="utf-8").read().split())
CTX = set(open("data/meta/alias_ctx.txt", encoding="utf-8").read().split())
CTX_PAT = re.compile(r"^(均|也|再度|集体)?(涨|跌|股份|公司|证券|:|封|触及)")
MKT = re.compile(r"涨停|跌停|涨超|跌超|涨逾|跌逾|涨近|跌近|涨幅|跌幅|拉升|跳水|走高|走低|走强|走弱|异动|竞价|"
                 r"收评|午评|早评|盘中|盘初|尾盘|板块|概念股|高开|低开|封板|连板|直线|大涨|大跌|"
                 r"净买入|净卖出|龙虎榜|主力资金|成交额|领涨|领跌|翻红|翻绿")

FOREIGN = re.compile(r"港股|恒指|恒生|H股|美股|纳斯达克|道指|标普|日经|欧股")

def norm(s):
    return unicodedata.normalize("NFKC", str(s)).replace(" ", "")

def load_alias(ym):
    d0 = ym.replace("-", "") + "15"
    v = al[(al["start"] <= d0) & (al["end"] >= d0) & (~al["alias"].isin(STOP))]
    own = v.groupby("alias")["ts_code"].nunique()
    v = v[v["alias"].isin(own[own == 1].index)].drop_duplicates("alias")
    a2c = v.set_index("alias")["ts_code"].to_dict()
    pat = re.compile("|".join(map(re.escape, sorted(a2c, key=len, reverse=True))))
    return a2c, pat

def find(text, a2c, pat):
    res = set()
    for m in pat.finditer(text):
        a, (s, e) = m.group(), m.span()
        if text[max(0, s - 2):s] == "港股":
            continue
        if a in CTX and not CTX_PAT.match(text[e:e + 6]):
            continue
        res.add(a)
    return res

def process(df, ym):
    df = df.copy()
    df["datetime"] = pd.to_datetime(df["datetime"], errors="coerce")
    df = df.dropna(subset=["datetime"])
    df["title"] = df["title"].fillna("").map(norm)
    df["content"] = df["content"].fillna("").map(norm)
    df["key"] = df["title"].where(df["title"].str.len() > 0, df["content"].str[:60])
    df["day"] = df["datetime"].dt.date
    dd = (df.sort_values("datetime").groupby(["day", "key"])
            .agg(datetime=("datetime", "first"), title=("title", "first"),
                 content=("content", "first"), src_count=("src", "nunique"))
            .reset_index())
    dd["ntype"] = np.where(dd["key"].str.contains(MKT), "行情", "事件")
    dd["news_id"] = [f"{ym}-{i}" for i in range(len(dd))]
    a2c, pat = load_alias(ym)
    rows = []
    for r in dd.itertuples():
        if FOREIGN.search(r.title):
            continue
        hit = {}
        for a in find(r.content, a2c, pat):
            hit[a2c[a]] = (1, a)
        for a in find(r.title, a2c, pat):
            hit[a2c[a]] = (2, a)
        m = re.match(r"^(.{2,12}?):", r.title)
        if m and m.group(1) in a2c:
            hit[a2c[m.group(1)]] = (3, m.group(1))
        for c, (lv, a) in hit.items():
            rows.append((r.news_id, r.datetime, c, lv, a, len(hit), r.ntype, r.src_count))
    mt = pd.DataFrame(rows, columns=["news_id", "datetime", "ts_code", "level", "alias",
                                     "n_codes", "ntype", "src_count"])
    return dd.drop(columns=["day", "key"]), mt

if len(sys.argv) > 1 and sys.argv[1] == "test":
    dd, mt = process(pd.read_pickle("data/meta/sample_week_news.pkl"), "2025-06")
    print("去重后新闻", len(dd), " 行情类占比", round((dd["ntype"] == "行情").mean(), 3))
    for lv in (3, 2, 1):
        print(f"级别>={lv} 的新闻占比", round(mt.loc[mt["level"] >= lv, "news_id"].nunique() / len(dd), 4))
    print("按类型的匹配条数:", mt.groupby(["ntype", "level"]).size().to_dict())
    print("\n上下文名单内别名的匹配:")
    x = mt[mt["alias"].isin(CTX)].merge(dd[["news_id", "title"]], on="news_id")
    for r in x.head(25).itertuples():
        print(r.level, "|", r.alias, "|", r.title[:50])
    print("\n事件类示例:")
    for r in dd[dd["ntype"] == "事件"].sample(8, random_state=0).itertuples():
        print(" ", r.title[:50])
    print("行情类示例:")
    for r in dd[dd["ntype"] == "行情"].sample(8, random_state=0).itertuples():
        print(" ", r.title[:50])
    sys.exit()

os.makedirs("data/news_dedup", exist_ok=True)
os.makedirs("data/news_match", exist_ok=True)
months = sorted(os.path.basename(p)[:-4] for p in glob.glob("data/news/sina/*.pkl"))
for ym in months:
    if os.path.exists(f"data/news_match/{ym}.pkl"):
        continue
    paths = [f"data/news/{s}/{ym}.pkl" for s in SRCS]
    if not all(os.path.exists(p) for p in paths):
        continue
    raw = pd.concat([pd.read_pickle(p).assign(src=s) for s, p in zip(SRCS, paths)])
    dd, mt = process(raw, ym)
    dd.to_pickle(f"data/news_dedup/{ym}.pkl")
    mt.to_pickle(f"data/news_match/{ym}.pkl")
    print(ym, "原始", len(raw), "去重", len(dd), "匹配记录", len(mt),
          "强匹配新闻", mt.loc[mt["level"] == 3, "news_id"].nunique(), flush=True)
print("完成（四个来源都下载好的月份才会处理，没处理到的月份下载完后重跑即可）")
