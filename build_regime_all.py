import pandas as pd
import qlib
from qlib.data import D
qlib.init(provider_uri="~/.qlib/qlib_data/cn_data", region="cn")
OUT = "examples/benchmarks_fixed/RegimeRankFormer"
for market, bench in [("csi300", "SH000300"), ("csi500", "SH000905"), ("csi1000", "SH000852")]:
    b = D.features([bench], ["$close"], "2004-01-01", "2025-12-29").reset_index()
    b = b.rename(columns={"$close": "c"}).set_index("datetime").sort_index()
    b["ret1"] = b["c"].pct_change()
    out = pd.DataFrame(index=b.index)
    for w in (5, 20, 60):
        out[f"bench_ret_{w}"] = b["c"].pct_change(w)
    for w in (5, 20, 60):
        out[f"bench_vol_{w}"] = b["ret1"].rolling(w).std()
    px = D.features(D.instruments(market), ["$close"], "2004-01-01", "2025-12-29").reset_index()
    ret = px.pivot(index="datetime", columns="instrument", values="$close").sort_index().pct_change()
    out["cs_std_1"] = ret.std(axis=1)
    out["up_ratio_1"] = (ret > 0).mean(axis=1)
    out = out.ffill().dropna()
    out.index.name = "datetime"
    out.reset_index().to_csv(f"{OUT}/regime_{market}.csv", index=False)
    print(market, out.shape, out.index.min().date(), out.index.max().date())
