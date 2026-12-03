import qlib
import pandas as pd
from qlib.data import D

PROVIDER_URI = "~/.qlib/qlib_data/cn_data"
REGION = "cn"
BENCH = "SH000905"
MARKET = "csi500"
START = "2004-01-01"
END = "2025-12-31"

qlib.init(provider_uri=PROVIDER_URI, region=REGION)

bench = D.features([BENCH], ["$close"], START, END).reset_index()
bench = bench.rename(columns={"$close": "bench_close"})
bench["datetime"] = pd.to_datetime(bench["datetime"])
bench = bench.sort_values("datetime")
bench["ret1"] = bench["bench_close"].pct_change()

for w in [5, 20, 60]:
    bench[f"bench_ret_{w}"] = bench["bench_close"].pct_change(w)
    bench[f"bench_vol_{w}"] = bench["ret1"].rolling(w).std()

universe = D.instruments(MARKET)
px = D.features(universe, ["$close"], START, END).reset_index()
px["datetime"] = pd.to_datetime(px["datetime"])

close_mat = px.pivot(index="datetime", columns="instrument", values="$close").sort_index()
ret_mat = close_mat.pct_change(fill_method=None)

reg = pd.DataFrame(index=ret_mat.index)
reg["cs_std_1"] = ret_mat.std(axis=1)
reg["up_ratio_1"] = (ret_mat > 0).mean(axis=1)

out = bench.set_index("datetime")[
    [
        "bench_ret_5", "bench_ret_20", "bench_ret_60",
        "bench_vol_5", "bench_vol_20", "bench_vol_60"
    ]
].join(reg, how="inner")

out = out.ffill().dropna().reset_index()
out.to_csv("regime_csi500.csv", index=False)

print(out.head())
print("saved: regime_csi500.csv")
print("rows:", len(out))
