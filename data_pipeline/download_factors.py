import os, time
import pandas as pd
import qlib
from qlib.data import D
import tushare as ts

qlib.init(provider_uri="~/.qlib/qlib_data/cn_data", region="cn")
pro = ts.pro_api(os.environ["TS_FACTOR_TOKEN"])
pro._DataApi__http_url = os.environ.get("TS_HTTP_URL", pro._DataApi__http_url)

days = [d.strftime("%Y%m%d") for d in D.calendar(start_time="2009-01-01", end_time="2025-12-29")]
for api in ["daily_basic", "moneyflow"]:
    os.makedirs(f"data/tushare/{api}", exist_ok=True)
    for i, d in enumerate(days):
        path = f"data/tushare/{api}/{d}.pkl"
        if os.path.exists(path):
            continue
        for k in range(5):
            try:
                df = getattr(pro, api)(trade_date=d)
                df.to_pickle(path)
                break
            except Exception as e:
                print(api, d, "重试", k, str(e)[:80], flush=True)
                time.sleep(5 * (k + 1))
        time.sleep(0.2)
        if i % 100 == 0:
            print(api, d, "行数", len(df), f"{i}/{len(days)}", flush=True)
print("全部完成", flush=True)
