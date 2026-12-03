import os, sys, glob, time, traceback
import pandas as pd

MODEL, MARKET = sys.argv[1], sys.argv[2]
ROOT = os.path.dirname(os.path.abspath(__file__))
FOLDER = os.path.join(ROOT, "examples", "benchmarks_fixed", MODEL)
OUT = os.path.join(ROOT, "results_p1", "bench_final.csv") if os.environ.get("FINAL") == "1" else os.path.join(ROOT, "baseline_valid_bench.csv")
os.chdir(FOLDER)
sys.path.insert(0, FOLDER)

import yaml
import qlib
from qlib.utils import init_instance_by_config
from qlib.data.dataset.handler import DataHandlerLP

TRAIN = ("2010-01-01", "2021-12-10")
VALID = ("2022-01-01", "2023-12-10")
TEST = ("2024-01-01", "2025-12-25")
FINAL = os.environ.get("FINAL") == "1"
SEED = int(os.environ.get("SEED", "0"))
EVAL = TEST if FINAL else VALID
Y1, Y2 = (2024, 2025) if FINAL else (2022, 2023)
if FINAL and os.path.exists(os.path.join(ROOT, "results_p1", "preds", f"{MARKET}_{MODEL}_base_s{SEED}_test.pkl")):
    print("跳过已完成", MARKET, MODEL, SEED)
    sys.exit(0)
LABEL = "Ref($close, -6)/Ref($close, -1) - 1"
qlib.init(provider_uri="~/.qlib/qlib_data/cn_data", region="cn")

yf = sorted(glob.glob(sys.argv[3] if len(sys.argv) > 3 else "workflow_config_*Alpha360*.yaml"))[0]
cfg = yaml.safe_load(open(yf, encoding="utf-8"))
task = cfg["task"]

def num(v):
    if isinstance(v, str):
        try:
            return float(v) if any(c in v for c in ".eE") else int(v)
        except ValueError:
            return v
    return v
mk = {k: num(v) for k, v in task["model"]["kwargs"].items()}
NATIVE = MODEL in ("TRA", "RegimeRankFormer")
for k in ("n_epochs", "train_epochs"):
    if k in mk and not NATIVE: mk[k] = 20
for k in ("early_stop", "patience"):
    if k in mk and not NATIVE: mk[k] = 5
if "regime_path" in mk:
    mk["regime_path"] = f"./regime_{MARKET}.csv"
for k in ("num_workers", "n_jobs"):
    if k in mk: mk[k] = 8
if "GPU" in mk:
    mk["GPU"] = 0
if "seed" in mk:
    mk["seed"] = SEED
task["model"]["kwargs"] = mk

dk = task["dataset"]["kwargs"]
dk["handler"]["kwargs"].update({
    "start_time": "2005-01-01", "end_time": "2025-12-29" if FINAL else "2023-12-29", "fit_start_time": TRAIN[0],
    "fit_end_time": TRAIN[1], "instruments": MARKET, "label": ([LABEL], ["LABEL0"])})
dk["segments"] = {"train": list(TRAIN), "valid": list(VALID), "test": list(EVAL)}
if "horizon" in dk:
    dk["horizon"] = 6

row, t0 = {"market": MARKET, "model": MODEL, "yaml": yf}, time.time()
try:
    ds = init_instance_by_config(task["dataset"])
    model = init_instance_by_config(task["model"])
    model.fit(ds)
    pred = model.predict(ds)
    if isinstance(pred, pd.DataFrame):
        pred = pred.iloc[:, 0]
    if pred.index.names[0] == "instrument":
        pred = pred.swaplevel()
    if FINAL:
        pred.to_pickle(os.path.join(ROOT, "results_p1", "preds", f"{MARKET}_{MODEL}_base_s{SEED}_test.pkl"))
    lab = ds.handler.fetch(slice(*EVAL), col_set="label", data_key=DataHandlerLP.DK_R).iloc[:, 0]
    df = pd.concat([pred.rename("p"), lab.rename("y")], axis=1, join="inner").dropna()
    g = df.groupby(level="datetime")
    ric = g.apply(lambda x: x["p"].corr(x["y"], method="spearman"))
    ic = g.apply(lambda x: x["p"].corr(x["y"]))
    row.update({"IC": ic.mean(), "RankIC": ric.mean(), "RankICIR": ric.mean() / ric.std(),
                "RankIC_y1": ric[ric.index.year == Y1].mean(),
                "RankIC_y2": ric[ric.index.year == Y2].mean(), "seed": SEED, "n_days": len(ric), "error": ""})
except Exception as e:
    traceback.print_exc()
    row["error"] = str(e)[:200]
row["minutes"] = round((time.time() - t0) / 60, 1)
pd.DataFrame([row]).to_csv(OUT, mode="a", header=not os.path.exists(OUT), index=False)
print("RESULT", row, flush=True)
