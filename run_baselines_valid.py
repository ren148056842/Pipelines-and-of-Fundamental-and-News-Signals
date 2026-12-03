import time, traceback
import pandas as pd
import sys, inspect, torch
_R = torch.optim.lr_scheduler.ReduceLROnPlateau
class _RP(_R):
    def __init__(self, *a, verbose=None, **k):
        super().__init__(*a, **k)
torch.optim.lr_scheduler.ReduceLROnPlateau = _RP
import qlib
from qlib.utils import init_instance_by_config
from qlib.data.dataset import DatasetH, TSDatasetH
from qlib.data.dataset.handler import DataHandlerLP

qlib.init(provider_uri="~/.qlib/qlib_data/cn_data", region="cn")
TRAIN = ("2010-01-01", "2021-12-10")
VALID = ("2022-01-01", "2023-12-10")
LABEL = "Ref($close, -6)/Ref($close, -1) - 1"
COLS = ["RESI5", "WVMA5", "RSQR5", "KLEN", "RSQR10", "CORR5", "CORD5", "CORR10", "ROC60", "RESI10",
        "VSTD5", "RSQR60", "CORR60", "WVMA60", "STD5", "RSQR20", "CORD60", "CORD10", "CORR20", "KLOW"]

def make_handler(market, ts):
    kw = {"start_time": "2005-01-01", "end_time": "2023-12-29", "fit_start_time": TRAIN[0],
          "fit_end_time": TRAIN[1], "instruments": market, "label": ([LABEL], ["LABEL0"])}
    if ts:
        kw["infer_processors"] = [
            {"class": "FilterCol", "kwargs": {"fields_group": "feature", "col_list": COLS}},
            {"class": "RobustZScoreNorm", "kwargs": {"fields_group": "feature", "clip_outlier": True}},
            {"class": "Fillna", "kwargs": {"fields_group": "feature"}}]
        kw["learn_processors"] = [{"class": "DropnaLabel"},
                                  {"class": "CSRankNorm", "kwargs": {"fields_group": "label"}}]
    return init_instance_by_config({"class": "Alpha158", "module_path": "qlib.contrib.data.handler", "kwargs": kw})

RNN = {"d_feat": 20, "hidden_size": 64, "num_layers": 2, "dropout": 0.0, "n_epochs": 100, "lr": 1e-3,
       "early_stop": 10, "batch_size": 800, "metric": "loss", "loss": "mse", "n_jobs": 8, "GPU": 0}
MODELS = {
    "LightGBM": (False, {"class": "LGBModel", "module_path": "qlib.contrib.model.gbdt", "kwargs": {
        "loss": "mse", "colsample_bytree": 0.8879, "learning_rate": 0.05, "subsample": 0.8789,
        "lambda_l1": 205.6999, "lambda_l2": 580.9768, "max_depth": 8, "num_leaves": 210,
        "num_threads": 16, "seed": 0, "early_stopping_rounds": 100, "num_boost_round": 2000}}),
    "XGBoost": (False, {"class": "XGBModel", "module_path": "qlib.contrib.model.xgboost", "kwargs": {
        "eval_metric": "rmse", "colsample_bytree": 0.8879, "eta": 0.0421, "max_depth": 8,
        "subsample": 0.8789, "nthread": 16, "tree_method": "hist"}}),
    "CatBoost": (False, {"class": "CatBoostModel", "module_path": "qlib.contrib.model.catboost_model", "kwargs": {
        "loss": "RMSE", "learning_rate": 0.0421, "subsample": 0.8789, "max_depth": 6, "num_leaves": 100,
        "thread_count": 16, "grow_policy": "Lossguide", "bootstrap_type": "Poisson"}}),
    "MLP": (False, {"class": "DNNModelPytorch", "module_path": "qlib.contrib.model.pytorch_nn", "kwargs": {
        "loss": "mse", "lr": 0.002, "optimizer": "adam", "max_steps": 8000, "batch_size": 8192,
        "GPU": 0, "weight_decay": 0.0002, "pt_model_kwargs": {"input_dim": 158}}}),
    "LSTM": (True, {"class": "LSTM", "module_path": "qlib.contrib.model.pytorch_lstm_ts", "kwargs": RNN}),
    "GRU": (True, {"class": "GRU", "module_path": "qlib.contrib.model.pytorch_gru_ts", "kwargs": RNN}),
    "ALSTM": (True, {"class": "ALSTM", "module_path": "qlib.contrib.model.pytorch_alstm_ts",
                     "kwargs": {**RNN, "rnn_type": "GRU"}}),
    "Transformer": (True, {"class": "TransformerModel", "module_path": "qlib.contrib.model.pytorch_transformer_ts",
                           "kwargs": {"d_feat": 20, "n_epochs": 100, "lr": 1e-4, "early_stop": 10,
                                      "batch_size": 800, "n_jobs": 8, "GPU": 0}}),
    "GATs": (True, {"class": "GATs", "module_path": "qlib.contrib.model.pytorch_gats_ts", "kwargs": {
        "d_feat": 20, "hidden_size": 64, "num_layers": 2, "dropout": 0.7, "n_epochs": 200, "lr": 1e-4,
        "early_stop": 10, "metric": "loss", "loss": "mse", "base_model": "LSTM", "model_path": None, "GPU": 0}}),
    "GATs_fixed": (True, {"class": "GATsFixed", "module_path": "gats_fixed", "kwargs": {
        "d_feat": 20, "hidden_size": 64, "num_layers": 2, "dropout": 0.7, "n_epochs": 200, "lr": 1e-4,
        "early_stop": 10, "metric": "loss", "loss": "mse", "base_model": "LSTM", "model_path": None, "GPU": 0}}),
    "Localformer": (True, {"class": "LocalformerModel", "module_path": "qlib.contrib.model.pytorch_localformer_ts",
        "kwargs": {"d_feat": 20, "seed": 0, "n_jobs": 8, "GPU": 0}}),
}

OUT = "baseline_valid_%s.csv" % (sys.argv[1].replace(",", "_") if len(sys.argv) > 1 else "all")
rows = []
import os
MARKETS = os.environ.get("MARKETS", "csi300,csi500,csi1000").split(",")
for market in MARKETS:
    hd = {False: make_handler(market, False), True: make_handler(market, True)}
    label = hd[False].fetch(slice(*VALID), col_set="label", data_key=DataHandlerLP.DK_R).iloc[:, 0]
    for name, (ts, cfg) in MODELS.items():
        if len(sys.argv) > 1 and name not in sys.argv[1].split(","):
            continue
        t0 = time.time()
        try:
            seg = {"train": TRAIN, "valid": VALID, "test": VALID}
            ds = TSDatasetH(handler=hd[True], segments=seg, step_len=20) if ts else DatasetH(hd[False], seg)
            model = init_instance_by_config(cfg)
            model.fit(ds)
            pred = model.predict(ds, segment="valid") if "segment" in inspect.signature(model.predict).parameters else model.predict(ds)
            df = pd.concat([pred.rename("p"), label.rename("y")], axis=1, join="inner").dropna()
            ric = df.groupby(level="datetime").apply(lambda x: x["p"].corr(x["y"], method="spearman"))
            ic = df.groupby(level="datetime").apply(lambda x: x["p"].corr(x["y"]))
            r = {"market": market, "model": name, "IC": ic.mean(), "RankIC": ric.mean(),
                 "RankICIR": ric.mean() / ric.std(), "RankIC_2022": ric[ric.index.year == 2022].mean(),
                 "RankIC_2023": ric[ric.index.year == 2023].mean(), "n_days": len(ric),
                 "minutes": round((time.time() - t0) / 60, 1), "error": ""}
        except Exception as e:
            traceback.print_exc()
            r = {"market": market, "model": name, "error": str(e)[:200],
                 "minutes": round((time.time() - t0) / 60, 1)}
        rows.append(r)
        print("RESULT", r, flush=True)
        pd.DataFrame(rows).to_csv(OUT, index=False)
print(pd.DataFrame(rows).to_string())
