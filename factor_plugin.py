"""
论文一: 多源特征插件 (qlib 原生流程)

把 tushare 因子 / 新闻特征 (每日截面排序后标准化) 作为额外特征列, 拼接到 Alpha158 之后,
使 qlib 自带的所有模型 (LightGBM、LSTM、ALSTM、GATs 等) 无需改动即可使用。

1) 先生成插件特征文件 (只需运行一次):
       python factor_plugin.py
   输出 data/features/plugin_extra.pkl, 索引 (datetime, instrument), 37 列
2) 在 handler 中使用 PluginLoader 代替 QlibDataLoader (见 run_plugin.py)
"""
import numpy as np
import pandas as pd
from qlib.data.dataset.loader import QlibDataLoader

EXTRA_PATH = "data/features/plugin_extra.pkl"
FAC_COLS = ["f_ep", "f_bp", "f_sp", "f_dv", "f_lncmv", "f_lntmv", "f_turn", "f_turn_rel20", "f_vr",
            "f_bignet_5", "f_smallnet_5", "f_bignet_20", "f_smallnet_20"]
NEWS_COLS = ["s_evt_strong_1", "s_evt_strong_5", "s_evt_strong_20", "s_evt_title_1", "s_evt_title_5",
             "s_evt_title_20", "s_mkt_1", "s_mkt_5", "s_mkt_20", "s_any_1", "s_any_5", "s_any_20",
             "s_src_5", "s_any_abn", "s_days_since", "s_evtsent_5", "s_evtsent_20", "s_annsent_5",
             "s_mktsent_5", "p_evt_title_5", "p_mkt_5", "p_any_5", "p_any_abn", "p_evtsent_5"]
FEATSETS = {"base": [], "fac": FAC_COLS, "news": NEWS_COLS, "fac_news": FAC_COLS + NEWS_COLS}


class PluginLoader(QlibDataLoader):
    """在 QlibDataLoader 的结果后拼接额外特征列 (按 datetime, instrument 对齐)"""

    def __init__(self, extra_cols=None, extra_path=EXTRA_PATH, **kwargs):
        super().__init__(**kwargs)
        self.extra_cols = list(extra_cols or [])
        self.extra = pd.read_pickle(extra_path)[self.extra_cols] if self.extra_cols else None

    def load(self, instruments=None, start_time=None, end_time=None):
        df = super().load(instruments, start_time, end_time)
        if self.extra is None:
            return df
        e = self.extra.reindex(df.index).astype("float32")
        feat = pd.concat([df["feature"], e], axis=1)
        return pd.concat({"feature": feat, "label": df["label"]}, axis=1)


if __name__ == "__main__":
    ts = pd.read_pickle("data/features/ts_factor.pkl")[FAC_COLS]
    ns = pd.read_pickle("data/features/news_stock.pkl")[NEWS_COLS]
    df = ts.join(ns, how="left")
    del ts, ns
    rk = df.groupby(level="datetime").rank(pct=True)
    z = ((rk - 0.5) * np.sqrt(12.0)).astype("float32")
    z.to_pickle(EXTRA_PATH)
    print("插件特征", z.shape, "已保存到", EXTRA_PATH)
    print("各列缺失率:", z.isna().mean().round(3).to_dict())
