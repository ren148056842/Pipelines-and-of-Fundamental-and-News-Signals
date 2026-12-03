import os, time
import pandas as pd
import tushare as ts

pro = ts.pro_api(os.environ["TS_NEWS_TOKEN"])
pro._DataApi__http_url = os.environ.get("TS_HTTP_URL", pro._DataApi__http_url)
OUT = "data/news"
FMT = "%Y-%m-%d %H:%M:%S"
SRCS = ["sina", "eastmoney", "10jqka", "yuncaijing"]

def call(src, s, e):
    msg = ""
    for k in range(5):
        try:
            return pro.news(src=src, start_date=s, end_date=e)
        except Exception as ex:
            msg = str(ex)[:80]
            time.sleep(5 * (k + 1))
    raise RuntimeError(f"{src} {s} {e} {msg}")

def fetch(src, s, e, cap):
    df = call(src, s.strftime(FMT), e.strftime(FMT))
    time.sleep(0.3)
    if len(df) >= cap and (e - s) > pd.Timedelta(minutes=20):
        m = s + (e - s) / 2
        return pd.concat([fetch(src, s, m, cap), fetch(src, m, e, cap)])
    return df

# ---------- 1. 探测单次上限 ----------
cap = 10**9
for s, e in [("2025-04-07 00:00:00", "2025-04-07 23:59:59"),
             ("2025-04-07 00:00:00", "2025-04-10 23:59:59")]:
    full = len(call("sina", s, e))
    hours = pd.date_range(s, e, freq="h")
    parts = sum(len(call("sina", h.strftime(FMT), (h + pd.Timedelta(minutes=59, seconds=59)).strftime(FMT)))
                for h in hours)
    print(f"上限探测 {s}~{e}: 一次取={full} 分小时合计={parts}", flush=True)
    if full < parts * 0.98:
        cap = min(cap, full)
print("判定单次上限 cap =", cap, flush=True)
if cap == 10**9:
    cap = 2000
    print("未触及上限，保守设 cap=2000", flush=True)

# ---------- 2. 2021-2025 覆盖探测 ----------
allsrc = SRCS + ["cls", "wallstreetcn", "yicai"]
print("月份     " + " ".join(f"{s:>12}" for s in allsrc), flush=True)
for y in range(2021, 2026):
    for mth in (1, 4, 7, 10):
        d = pd.Timestamp(f"{y}-{mth:02d}-12")
        while d.weekday() >= 5:
            d += pd.Timedelta(days=1)
        ds = d.strftime("%Y-%m-%d")
        row = [len(call(s, f"{ds} 10:00:00", f"{ds} 11:00:00")) for s in allsrc]
        print(ds, " ".join(f"{r:>12}" for r in row), flush=True)

# ---------- 3. 下载 ----------
months = pd.period_range("2018-10", "2025-12", freq="M")
for src in SRCS:
    os.makedirs(f"{OUT}/{src}", exist_ok=True)
    for p in months:
        path = f"{OUT}/{src}/{p}.pkl"
        if os.path.exists(path):
            continue
        frames = []
        for d in pd.date_range(p.start_time, p.end_time.normalize(), freq="D"):
            if d > pd.Timestamp("2025-12-29"):
                break
            frames.append(fetch(src, d, d + pd.Timedelta(hours=23, minutes=59, seconds=59), cap))
        df = pd.concat(frames).drop_duplicates(subset=["datetime", "title"])
        df.to_pickle(path)
        print(src, p, "条数", len(df), flush=True)
print("新闻下载全部完成", flush=True)
