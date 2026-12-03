import glob, os, re, subprocess
from collections import Counter
c = Counter()
for f in glob.glob("results_p1/preds/*_test.pkl") + glob.glob("results/preds/*_master_s*_test.pkl"):
    n = os.path.basename(f)[:-9]
    m = re.match(r"^(csi\d+)_master_s\d+$", n)
    if m:
        c[(m.group(1), "MASTER", "base")] += 1
        continue
    m = re.match(r"^(csi\d+)_(.+?)_(base|fac_news|fac|news)_s\d+$", n)
    if m:
        c[m.groups()] += 1
A = ["LightGBM", "XGBoost", "CatBoost", "LSTM", "GRU", "ALSTM", "Localformer", "Transformer", "GATs"]
B = ["TRA", "MASTER", "KANGRU", "DLinear", "PatchTST", "PITS", "iTransformer", "Autoformer", "TimesNet",
     "TimeMixer", "Nonstationary_Transformer", "RegimeRankFormer", "Informer"]
need = {}
for mk in ["csi300", "csi500", "csi1000"]:
    for md in A:
        need[(mk, md, "base")] = 5
        for ft in (["fac"] if md == "GATs" else ["fac", "news", "fac_news"]):
            need[(mk, md, ft)] = 3
    for md in B:
        need[(mk, md, "base")] = 5 if md in ("TRA", "MASTER") else (1 if md == "Informer" else 3)
done = sum(min(c[k], v) for k, v in need.items())
print(f"总进度: {done}/{sum(need.values())} 个测试集预测已完成\n")
for mk in ["csi300", "csi500", "csi1000"]:
    print(f"== {mk}")
    for grp, models in [("队列A", A), ("队列B", B)]:
        line = []
        for md in models:
            for ft in ["base", "fac", "news", "fac_news"]:
                if (mk, md, ft) in need:
                    k = (mk, md, ft)
                    tag = md if ft == "base" else f"{md}-{ft}"
                    line.append(f"{tag} {c[k]}/{need[k]}")
        print(f"  {grp}: " + ", ".join(x for x in line if not x.endswith(f"/{x.split('/')[-1]}") or True))
print("\n当前正在运行:")
out = subprocess.run("ps -eo etime,args | grep -E 'run_plugin|run_bench_valid|train.py' | grep -v grep",
                     shell=True, capture_output=True, text=True).stdout
print(out.strip() or "(无)")
