"""L1 check: daily constituent counts with full-history vs truncated start_time."""
import qlib, pandas as pd
from qlib.data import D
qlib.init(provider_uri="~/.qlib/qlib_data/cn_data", region="cn")
rows = []
for mk in ["csi300", "csi500", "csi1000"]:
    full = D.features(D.instruments(mk), ["$close"], start_time="2005-01-01", end_time="2025-12-31")
    trunc = D.features(D.instruments(mk), ["$close"], start_time="2024-01-01", end_time="2025-12-31")
    for name, df in [("full", full), ("trunc", trunc)]:
        if df.index.names[0] != "datetime":
            df = df.swaplevel()
        df = df[df.index.get_level_values(0) >= pd.Timestamp("2024-01-01")]
        n = df.groupby(level=0).size()
        rows.append({"market": mk, "universe": name, "mean": n.mean(), "min": n.min(), "max": n.max()})
print(pd.DataFrame(rows).round(1).to_string(index=False))
