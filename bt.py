"""
论文一回测脚本: 读取测试期预测, 用 qlib TopkDropoutStrategy 回测, 并汇总手续费、滑点、敏感性、稳定性指标。

预测来源 (自动识别):
  results_p1/preds/<market>_<model>_<feat>_s<seed>_test.pkl     (run_plugin.py / run_bench_valid.py)
  results/preds/<market>_master_s<seed>_test.pkl                 (train.py --model master --final)
  results_p1/preds_ens/<market>_<model>_<feat>_ens_test.pkl      (由 ens 模式生成的多种子平均预测)

三种模式:
  python bt.py ens                                  # 生成多种子平均预测 (每日截面标准化后取平均)
  python bt.py run --deal close --topk 50 --ndrop 5 [--src seed|ens] [--feat base] [--models A,B]
        对每个预测做"零成本"回测, 保存每日 收益/基准/换手 到 results_p1/bt/<deal>_k<topk>_d<ndrop>/
        (手续费与冲击成本在汇总时按换手率解析计算, 无需重复回测)
  python bt.py summary
        读取全部已保存的回测, 计算各成本/冲击情景下的指标与逐年表现, 输出 results_p1/bt_summary.csv、bt_yearly.csv

回测设定: 账户 1 亿; 涨跌停阈值 0.095 (不可成交); 基准为各自指数;
测试期 2024-01-02 ~ 2025-12-25。成交价 close 表示 t 日预测、t+1 日收盘成交, 与标签定义一致。
成本按 换手 × 单边费率 计算 (qlib 的 turnover = 当日买卖总额 / 账户总值)。
"""
import argparse
import glob
import os
import re
import numpy as np
import pandas as pd

BENCH = {"csi300": "SH000300", "csi500": "SH000905", "csi1000": "SH000852"}
START, END = "2024-01-02", "2025-12-25"
COSTS = {"0/0": (0, 0), "5/15": (5, 15), "10/20": (10, 20), "20/30": (20, 30)}   # 买/卖, 单位 bp
IMPACTS = [0, 5, 10, 20]                                                        # 额外冲击成本, 每边 bp
PAT = re.compile(r"^(csi\d+)_(.+?)_(base|fac_news|fac|news)_(s\d+|ens)$")
PAT_MASTER = re.compile(r"^(csi\d+)_master_(s\d+)$")
N_YEAR = 238


def parse(path):
    n = os.path.basename(path)[:-len("_test.pkl")]
    m = PAT_MASTER.match(n)
    if m:
        return m.group(1), "MASTER", "base", m.group(2)
    m = PAT.match(n)
    if m:
        return m.group(1), m.group(2), m.group(3), m.group(4)
    return None


def pred_files(src):
    if src == "ens":
        fs = glob.glob("results_p1/preds_ens/*_test.pkl")
    else:
        fs = glob.glob("results_p1/preds/*_test.pkl") + glob.glob("results/preds/*_master_s*_test.pkl")
    return sorted(f for f in fs if parse(f))


def load_pred(f):
    s = pd.read_pickle(f)
    if isinstance(s, pd.DataFrame):
        s = s.iloc[:, 0]
    if s.index.names[0] != "datetime":
        s = s.swaplevel()
    return s.sort_index().dropna()


def cmd_ens(a):
    os.makedirs("results_p1/preds_ens", exist_ok=True)
    groups = {}
    for f in pred_files("seed"):
        mk, md, ft, sd = parse(f)
        groups.setdefault((mk, md, ft), []).append(f)
    for (mk, md, ft), fs in groups.items():
        zs = []
        for f in fs:
            s = load_pred(f)
            g = s.groupby(level="datetime")
            zs.append((s - g.transform("mean")) / (g.transform("std") + 1e-12))
        e = pd.concat(zs, axis=1).mean(axis=1)
        e.to_pickle(f"results_p1/preds_ens/{mk}_{md}_{ft}_ens_test.pkl")
        print("平均预测", mk, md, ft, "种子数", len(fs), flush=True)


def cmd_run(a):
    import qlib
    from qlib.backtest import backtest, executor as qexe
    from qlib.contrib.strategy import TopkDropoutStrategy
    qlib.init(provider_uri="~/.qlib/qlib_data/cn_data", region="cn")
    out_dir = f"results_p1/bt/{a.deal}_k{a.topk}_d{a.ndrop}"
    os.makedirs(out_dir, exist_ok=True)
    feats = set(a.feat.split(",")) if a.feat else None
    models = set(a.models.split(",")) if a.models else None
    for f in pred_files(a.src):
        mk, md, ft, sd = parse(f)
        if (feats and ft not in feats) or (models and md not in models) or (a.markets and mk not in a.markets.split(",")):
            continue
        out = f"{out_dir}/{mk}_{md}_{ft}_{sd}.pkl"
        if os.path.exists(out):
            continue
        try:
            strat = TopkDropoutStrategy(signal=load_pred(f), topk=a.topk, n_drop=a.ndrop)
            exe = qexe.SimulatorExecutor(time_per_step="day", generate_portfolio_metrics=True, verbose=False)
            pm, _ = backtest(start_time=START, end_time=END, strategy=strat, executor=exe,
                             benchmark=BENCH[mk], account=1e8,
                             exchange_kwargs={"freq": "day", "limit_threshold": 0.095, "deal_price": a.deal,
                                              "open_cost": 0.0, "close_cost": 0.0, "min_cost": 0.0})
            rep = pm["1day"][0][["return", "bench", "turnover"]]
            rep.to_pickle(out)
            ex = rep["return"] - rep["bench"]
            print(f"{mk} {md} {ft} {sd} 年化超额(零成本) {ex.mean() * N_YEAR:.4f} 日均换手 {rep['turnover'].mean():.4f}", flush=True)
        except Exception as e:
            print("失败", f, str(e)[:150], flush=True)


def metrics(r):
    nav = r.cumsum()
    return {"ann": r.mean() * N_YEAR, "IR": r.mean() / (r.std() + 1e-12) * np.sqrt(N_YEAR),
            "MDD": (nav - nav.cummax()).min()}


def cmd_summary(a):
    rows, yrows = [], []
    for f in sorted(glob.glob("results_p1/bt/*/*.pkl")):
        cfg = os.path.basename(os.path.dirname(f))
        deal, k, d = cfg.split("_")
        p = parse(os.path.basename(f)[:-4] + "_test.pkl")
        if p is None:
            continue
        mk, md, ft, sd = p
        rep = pd.read_pickle(f)
        gross = rep["return"] - rep["bench"]
        to = rep["turnover"]
        base = {"market": mk, "model": md, "feat": ft, "seed": sd, "deal": deal, "topk": int(k[1:]), "ndrop": int(d[1:]),
                "turnover": to.mean(), "breakeven_bp": gross.mean() / (to.mean() + 1e-12) * 1e4}
        for cname, (oc, cc) in COSTS.items():
            for imp in IMPACTS:
                cost = to / 2 * ((oc + imp) + (cc + imp)) / 1e4
                ex, ab = metrics(gross - cost), metrics(rep["return"] - cost)
                rows.append({**base, "cost": cname, "impact_bp": imp, "ann_excess": ex["ann"], "IR": ex["IR"],
                             "MDD_excess": ex["MDD"], "ann_abs": ab["ann"], "MDD_abs": ab["MDD"]})
        net = gross - to / 2 * (5 + 15) / 1e4
        for y, g in net.groupby(net.index.year):
            yrows.append({**base, "year": y, "ann_excess_net": g.mean() * N_YEAR,
                          "IR_net": g.mean() / (g.std() + 1e-12) * np.sqrt(N_YEAR)})
        for q, g in net.groupby(net.index.to_period("Q")):
            yrows.append({**base, "year": str(q), "ann_excess_net": g.mean() * N_YEAR,
                          "IR_net": g.mean() / (g.std() + 1e-12) * np.sqrt(N_YEAR)})
    pd.DataFrame(rows).to_csv("results_p1/bt_summary.csv", index=False)
    pd.DataFrame(yrows).to_csv("results_p1/bt_yearly.csv", index=False)
    print("汇总", len(rows), "行 -> results_p1/bt_summary.csv; 分期", len(yrows), "行 -> results_p1/bt_yearly.csv")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["ens", "run", "summary"])
    p.add_argument("--deal", default="close", choices=["close", "open", "vwap"])
    p.add_argument("--topk", type=int, default=50)
    p.add_argument("--ndrop", type=int, default=5)
    p.add_argument("--src", default="seed", choices=["seed", "ens"])
    p.add_argument("--feat", default="")
    p.add_argument("--models", default="")
    p.add_argument("--markets", default="")
    a = p.parse_args()
    {"ens": cmd_ens, "run": cmd_run, "summary": cmd_summary}[a.mode](a)
