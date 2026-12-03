"""Paper-1 sanity check: shuffle-label test on the unified benchmark pipeline.

Training labels are permuted within each trading day, so no stock-specific signal
remains. A leak-free pipeline must then give validation RankIC close to zero.
LightGBM is trained with a FIXED number of boosting rounds (no early stopping on
validation), so validation data play no role in training.

Usage:  python shuffle_test.py [csi300 csi500 csi1000]
Output: results_p1/shuffle_test.csv
"""
import os, sys, time
import numpy as np, pandas as pd, lightgbm as lgb
import qlib
from qlib.contrib.data.handler import Alpha158
from qlib.data.dataset import DatasetH
from qlib.data.dataset.handler import DataHandlerLP

qlib.init(provider_uri="~/.qlib/qlib_data/cn_data", region="cn")
TRAIN = ("2010-01-01", "2021-12-10"); VALID = ("2022-01-01", "2023-12-10")
COLS = ["RESI5","WVMA5","RSQR5","KLEN","RSQR10","CORR5","CORD5","CORR10","ROC60","RESI10",
        "VSTD5","RSQR60","CORR60","WVMA60","STD5","RSQR20","CORD60","CORD10","CORR20","KLOW"]
MARKETS = sys.argv[1:] or ["csi300", "csi500", "csi1000"]
ROUNDS, SEEDS = 300, [0, 1, 2]
OUT = "results_p1/shuffle_test.csv"


class A158Label5(Alpha158):
    def get_label_config(self):
        return ["Ref($close, -6)/Ref($close, -1) - 1"], ["LABEL0"]


def daily_rankic(pred, label):
    df = pd.DataFrame({"p": pred, "y": label}).dropna()
    ic = df.groupby(level="datetime").apply(lambda x: x["p"].rank().corr(x["y"].rank()))
    return ic


rows = []
for mk in MARKETS:
    t0 = time.time()
    h = A158Label5(
        instruments=mk, start_time="2005-01-01", end_time=VALID[1],   # 2005 start avoids universe truncation (L1)
        fit_start_time=TRAIN[0], fit_end_time=TRAIN[1],
        infer_processors=[{"class": "FilterCol", "kwargs": {"fields_group": "feature", "col_list": COLS}},
                          {"class": "RobustZScoreNorm", "kwargs": {"fields_group": "feature", "clip_outlier": True,
                                                                     "fit_start_time": TRAIN[0], "fit_end_time": TRAIN[1]}},
                          {"class": "Fillna", "kwargs": {"fields_group": "feature"}}],
        learn_processors=[{"class": "DropnaLabel"}, {"class": "CSZScoreNorm", "kwargs": {"fields_group": "label"}}],
    )
    ds = DatasetH(h, segments={"train": TRAIN, "valid": VALID})
    tr = ds.prepare("train", col_set=["feature", "label"], data_key=DataHandlerLP.DK_L)
    va = ds.prepare("valid", col_set=["feature", "label"], data_key=DataHandlerLP.DK_I)
    Xtr, ytr = tr["feature"].values, tr["label"].iloc[:, 0]
    Xva, yva = va["feature"], va["label"].iloc[:, 0]
    print(f"[{mk}] train {Xtr.shape}, valid {Xva.shape}, load {(time.time()-t0)/60:.1f} min", flush=True)
    params = dict(objective="regression", learning_rate=0.05, num_leaves=64, max_depth=8, subsample=0.8,
                  subsample_freq=1, colsample_bytree=0.8, lambda_l1=1.0, lambda_l2=1.0, verbose=-1, num_threads=8)
    for cond, seeds in [("true_label", [0]), ("shuffled", SEEDS)]:
        for sd in seeds:
            y = ytr.copy()
            if cond == "shuffled":
                rng = np.random.default_rng(sd)
                y = y.groupby(level="datetime", group_keys=False).apply(
                    lambda s: pd.Series(rng.permutation(s.values), index=s.index))
                y = y.reindex(ytr.index)
            m = lgb.train({**params, "seed": sd}, lgb.Dataset(Xtr, label=y.values), num_boost_round=ROUNDS)
            pred = pd.Series(m.predict(Xva.values), index=Xva.index)
            ic = daily_rankic(pred, yva)
            r = {"market": mk, "condition": cond, "seed": sd, "RankIC": ic.mean(),
                 "t_stat": ic.mean() / ic.std() * np.sqrt(len(ic)), "n_days": len(ic)}
            rows.append(r); print(r, flush=True)
            pd.DataFrame(rows).to_csv(OUT, index=False)
print("saved", OUT)
