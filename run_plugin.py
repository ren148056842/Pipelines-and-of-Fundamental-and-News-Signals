"""
论文一主评测脚本: qlib 原生模型 × 特征集 (base / fac / news / fac_news)

用法:
  python run_plugin.py --market csi300 --models LightGBM,ALSTM --feat base,fac --seeds 0
  python run_plugin.py --market csi300 --models ALSTM --feat base,fac --seeds 0,1,2,3,4 --final

  验证模式 (默认): 训练 2010-01-01~2021-12-10, 验证 2022-01-01~2023-12-10, 在验证期上评估
  最终模式 (--final): 同样的训练与验证 (验证集用于早停), 在测试期 2024-01-01~2025-12-25 上预测并评估

所有 handler 从 2005-01-01 开始加载 (规避 qlib 成分股截断问题)。
GATs 使用修复跨日期泄漏后的版本 (gats_fixed.GATsFixed)。
结果: results_p1/plugin_valid.csv 或 plugin_final.csv; 预测: results_p1/preds/
"""
import argparse
import inspect
import os
import time
import traceback
import pandas as pd
import torch
import qlib
from qlib.utils import init_instance_by_config
from qlib.data.dataset import DatasetH, TSDatasetH
from qlib.data.dataset.handler import DataHandlerLP
from qlib.contrib.data.loader import Alpha158DL
from factor_plugin import FEATSETS

p = argparse.ArgumentParser()
p.add_argument("--market", required=True)
p.add_argument("--models", required=True)
p.add_argument("--feat", default="base,fac")
p.add_argument("--seeds", default="0")
p.add_argument("--final", action="store_true")
args = p.parse_args()

qlib.init(provider_uri="~/.qlib/qlib_data/cn_data", region="cn")
TRAIN = ("2010-01-01", "2021-12-10")
VALID = ("2022-01-01", "2023-12-10")
TEST = ("2024-01-01", "2025-12-25")
LABEL = "Ref($close, -6)/Ref($close, -1) - 1"
COLS = ["RESI5", "WVMA5", "RSQR5", "KLEN", "RSQR10", "CORR5", "CORD5", "CORR10", "ROC60", "RESI10",
        "VSTD5", "RSQR60", "CORR60", "WVMA60", "STD5", "RSQR20", "CORD60", "CORD10", "CORR20", "KLOW"]
EVAL = TEST if args.final else VALID
END = "2025-12-29" if args.final else "2023-12-29"
os.makedirs("results_p1/preds", exist_ok=True)
OUT = "results_p1/plugin_final.csv" if args.final else "results_p1/plugin_valid.csv"


def make_handler(market, ts, extra):
    dl = {"class": "PluginLoader", "module_path": "factor_plugin", "kwargs": {
        "config": {"feature": Alpha158DL.get_feature_config(), "label": ([LABEL], ["LABEL0"])},
        "freq": "day", "extra_cols": extra}}
    if ts:
        infer = [{"class": "FilterCol", "kwargs": {"fields_group": "feature", "col_list": COLS + extra}},
                 {"class": "RobustZScoreNorm", "kwargs": {"fields_group": "feature", "clip_outlier": True,
                                                          "fit_start_time": TRAIN[0], "fit_end_time": TRAIN[1]}},
                 {"class": "Fillna", "kwargs": {"fields_group": "feature"}}]
        learn = [{"class": "DropnaLabel"}, {"class": "CSRankNorm", "kwargs": {"fields_group": "label"}}]
    else:
        infer = []
        learn = [{"class": "DropnaLabel"}, {"class": "CSZScoreNorm", "kwargs": {"fields_group": "label"}}]
    return init_instance_by_config({"class": "DataHandlerLP", "module_path": "qlib.data.dataset.handler", "kwargs": {
        "instruments": market, "start_time": "2005-01-01", "end_time": END, "data_loader": dl,
        "infer_processors": infer, "learn_processors": learn}})


def model_cfg(name, d_feat, seed):
    rnn = {"d_feat": d_feat, "hidden_size": 64, "num_layers": 2, "dropout": 0.0, "n_epochs": 100, "lr": 1e-3,
           "early_stop": 10, "batch_size": 800, "metric": "loss", "loss": "mse", "n_jobs": 8, "GPU": 0, "seed": seed}
    C = {
        "LightGBM": (False, {"class": "LGBModel", "module_path": "qlib.contrib.model.gbdt", "kwargs": {
            "loss": "mse", "colsample_bytree": 0.8879, "learning_rate": 0.05, "subsample": 0.8789,
            "lambda_l1": 205.6999, "lambda_l2": 580.9768, "max_depth": 8, "num_leaves": 210,
            "num_threads": 16, "seed": seed, "early_stopping_rounds": 100, "num_boost_round": 2000}}),
        "XGBoost": (False, {"class": "XGBModel", "module_path": "qlib.contrib.model.xgboost", "kwargs": {
            "eval_metric": "rmse", "colsample_bytree": 0.8879, "eta": 0.0421, "max_depth": 8,
            "subsample": 0.8789, "nthread": 16, "tree_method": "hist", "seed": seed}}),
        "CatBoost": (False, {"class": "CatBoostModel", "module_path": "qlib.contrib.model.catboost_model", "kwargs": {
            "loss": "RMSE", "learning_rate": 0.0421, "subsample": 0.8789, "max_depth": 6, "num_leaves": 100,
            "thread_count": 16, "grow_policy": "Lossguide", "bootstrap_type": "Poisson", "random_seed": seed}}),
        "LSTM": (True, {"class": "LSTM", "module_path": "qlib.contrib.model.pytorch_lstm_ts", "kwargs": rnn}),
        "GRU": (True, {"class": "GRU", "module_path": "qlib.contrib.model.pytorch_gru_ts", "kwargs": rnn}),
        "ALSTM": (True, {"class": "ALSTM", "module_path": "qlib.contrib.model.pytorch_alstm_ts",
                         "kwargs": {**rnn, "rnn_type": "GRU"}}),
        "Transformer": (True, {"class": "TransformerModel", "module_path": "qlib.contrib.model.pytorch_transformer_ts",
                               "kwargs": {"d_feat": d_feat, "n_epochs": 100, "lr": 1e-4, "early_stop": 10,
                                          "batch_size": 800, "n_jobs": 8, "GPU": 0, "seed": seed}}),
        "Localformer": (True, {"class": "LocalformerModel", "module_path": "qlib.contrib.model.pytorch_localformer_ts",
                               "kwargs": {"d_feat": d_feat, "seed": seed, "n_jobs": 8, "GPU": 0}}),
        "GATs": (True, {"class": "GATsFixed", "module_path": "gats_fixed", "kwargs": {
            "d_feat": d_feat, "hidden_size": 64, "num_layers": 2, "dropout": 0.7, "n_epochs": 200, "lr": 1e-4,
            "early_stop": 10, "metric": "loss", "loss": "mse", "base_model": "LSTM", "model_path": None,
            "GPU": 0, "seed": seed}}),
    }
    return C[name]


def evaluate(pred, label):
    df = pd.concat([pred.rename("p"), label.rename("y")], axis=1, join="inner").dropna()
    g = df.groupby(level="datetime")
    ric = g[["p", "y"]].apply(lambda x: x["p"].corr(x["y"], method="spearman"))
    ic = g[["p", "y"]].apply(lambda x: x["p"].corr(x["y"]))
    yr = ric.index.year
    out = {"IC": ic.mean(), "ICIR": ic.mean() / ic.std(), "RankIC": ric.mean(), "RankICIR": ric.mean() / ric.std(),
           "n_days": len(ric)}
    for y in ((2024, 2025) if args.final else (2022, 2023)):
        out[f"RankIC_{y}"] = ric[yr == y].mean()
    return out


models = [m for m in args.models.split(",") if m]
feats = [f for f in args.feat.split(",") if f]
seeds = [int(s) for s in args.seeds.split(",") if s]
seg = {"train": TRAIN, "valid": VALID, "test": EVAL}
for feat in feats:
    extra = FEATSETS[feat]
    H = {}
    for ts in sorted(set(model_cfg(m, 0, 0)[0] for m in models)):
        H[ts] = make_handler(args.market, ts, extra)
    label = H[next(iter(H))].fetch(slice(*EVAL), col_set="label", data_key=DataHandlerLP.DK_R).iloc[:, 0]
    for name in models:
        ts, _ = model_cfg(name, 0, 0)
        d_feat = len(COLS) + len(extra)
        for seed in seeds:
            t0 = time.time()
            row = {"market": args.market, "model": name, "feat": feat, "seed": seed,
                   "split": "test" if args.final else "valid"}
            yrs = (2024, 2025) if args.final else (2022, 2023)
            row.update({k: None for k in ["IC", "ICIR", "RankIC", "RankICIR", "n_days"] + [f"RankIC_{y}" for y in yrs]})
            pred_path = f"results_p1/preds/{args.market}_{name}_{feat}_s{seed}_{row['split']}.pkl"
            if os.path.exists(pred_path):
                print("跳过已完成", pred_path, flush=True)
                continue
            try:
                torch.manual_seed(seed)
                ds = TSDatasetH(handler=H[ts], segments=seg, step_len=20) if ts else DatasetH(H[ts], seg)
                model = init_instance_by_config(model_cfg(name, d_feat, seed)[1])
                model.fit(ds)
                pred = model.predict(ds, segment="test") if "segment" in inspect.signature(model.predict).parameters \
                    else model.predict(ds)
                if isinstance(pred, pd.DataFrame):
                    pred = pred.iloc[:, 0]
                pred.to_pickle(f"results_p1/preds/{args.market}_{name}_{feat}_s{seed}_{row['split']}.pkl")
                row.update(evaluate(pred, label))
                row["error"] = ""
            except Exception as e:
                traceback.print_exc()
                row["error"] = str(e)[:200]
            row["minutes"] = round((time.time() - t0) / 60, 1)
            pd.DataFrame([row]).to_csv(OUT, mode="a", header=not os.path.exists(OUT), index=False)
            print("RESULT", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)
