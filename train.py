"""
统一训练脚本: NGFN、消融版本、MASTER 以及"同等信息对照"组，全部用同一套数据和训练流程。

示例:
  python train.py --market csi300 --model ngfn --seed 0
  python train.py --market csi300 --model ngfn --ablation no_gate,no_cross
  python train.py --market csi300 --model master
  python train.py --market csi300 --model concat          # 同等信息对照: 全部特征直接拼接
  python train.py --market csi300 --model ngfn --final    # 最终实验: 额外输出测试期预测

模型:
  ngfn          完整模型
  gru           只用 Alpha158 序列 (GRU + 时间注意力)
  concat        GRU + 全部因子组直接拼接 (无门控、无缺失感知、无截面交互)
  concat_cross  concat + 截面交互
  master        MASTER (AAAI 2024) 官方网络结构, 市场信息用 63 维指数量价状态

消融 (--ablation, 逗号分隔, 仅对 ngfn 有意义):
  no_gate  no_missing  no_cross  no_news  no_factor  no_sent
  no_news_state  no_price_state  no_state  mse_only  sent_gen  short_train
"""
import argparse
import os
import sys
import time
import pickle
import copy
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from ngfn import NGFN, RelGAT

p = argparse.ArgumentParser()
p.add_argument("--market", required=True)
p.add_argument("--model", default="ngfn", choices=["ngfn", "gru", "concat", "concat_cross", "master", "relgat"])
p.add_argument("--rel", default="industry,event", help="relgat 的关系先验: industry / event(新闻事件共现) / mkt(行情类共现), 逗号分隔")
p.add_argument("--win", type=int, default=60, help="新闻共现关系的回看交易日数")
p.add_argument("--alpha", default="cs", choices=["cs", "ts"], help="cs: 每日截面稳健标准化; ts: 训练期整体稳健标准化 (同 qlib)")
p.add_argument("--feat20", action="store_true", help="只用 qlib baseline 预选的 20 个 Alpha158 特征")
p.add_argument("--enc", default="lstm", choices=["lstm", "alstm"], help="relgat 的量价编码器")
p.add_argument("--backbone", default=None, choices=["gru", "master"], help="默认: gru 模型用 gru, 其余用 master")
p.add_argument("--fusion", default="residual", choices=["residual", "softmax"])
p.add_argument("--gate_init", type=float, default=-2.0)
p.add_argument("--fixed_epochs", action="store_true", help="不早停, 训练满 --epochs 轮后取最后一轮 (用于泄漏检验)")
p.add_argument("--ablation", default="")
p.add_argument("--seed", type=int, default=0)
p.add_argument("--T", type=int, default=None)
p.add_argument("--d", type=int, default=None)
p.add_argument("--heads", type=int, default=4)
p.add_argument("--dropout", type=float, default=None)
p.add_argument("--lr", type=float, default=None)
p.add_argument("--wd", type=float, default=1e-4)
p.add_argument("--epochs", type=int, default=40)
p.add_argument("--patience", type=int, default=8)
p.add_argument("--ic_weight", type=float, default=None)
p.add_argument("--tau", type=float, default=1.0)
p.add_argument("--final", action="store_true")
p.add_argument("--shuffle_label", action="store_true", help="泄漏检验: 训练标签在每日截面内随机打乱")
p.add_argument("--tag", default="")
args = p.parse_args()

ABL = set(a for a in args.ablation.split(",") if a)
KNOWN = {"no_gate", "no_missing", "no_cross", "no_news", "no_factor", "no_sent", "no_news_state",
         "no_price_state", "no_state", "mse_only", "sent_gen", "short_train", "backbone_only", "no_rel", "no_graph"}
assert ABL <= KNOWN, f"未知消融: {ABL - KNOWN}"
IS_MASTER = args.model == "master"
IS_REL = args.model == "relgat"
RELS = [r for r in args.rel.split(",") if r] if IS_REL and "no_rel" not in ABL else []
BACKBONE = args.backbone or ("gru" if args.model == "gru" else "master")
HEAVY = IS_MASTER or BACKBONE == "master"
LR = args.lr if args.lr is not None else (8e-6 if IS_MASTER else (1e-4 if IS_REL else (1e-5 if HEAVY else 2e-4)))
DIM = args.d if args.d is not None else (64 if IS_REL else (256 if HEAVY else 128))
DROP = args.dropout if args.dropout is not None else (0.5 if (HEAVY or IS_REL) else 0.2)
FUSION = "concat" if ("no_gate" in ABL or args.model in ("concat", "concat_cross")) else args.fusion
ICW = args.ic_weight if args.ic_weight is not None else (0.0 if IS_MASTER or "mse_only" in ABL else 1.0)

TRAIN = ("2018-10-08" if "short_train" in ABL else "2010-01-01", "2021-12-10")
VALID = ("2022-01-01", "2023-12-10")
TEST = ("2024-01-01", "2025-12-25")

torch.manual_seed(args.seed)
np.random.seed(args.seed)
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
name = f"{args.market}_{args.model}" + ("-" + args.enc + "-" + ("+".join(RELS) or "norel") if IS_REL else ("" if IS_MASTER else f"-{BACKBONE}")) + ("-softmax" if FUSION == "softmax" else "") + (("_" + "+".join(sorted(ABL))) if ABL else "") \
       + ("" if args.alpha == "cs" else "-ts") + ("-f20" if args.feat20 else "") + (f"_{args.tag}" if args.tag else "") + (f"_shuf" if args.shuffle_label else "") + f"_s{args.seed}"
os.makedirs("results/preds", exist_ok=True)
os.makedirs("results/models", exist_ok=True)
print("运行:", name, "| lr", LR, "| d", DIM, "| dropout", DROP, "| 融合", FUSION, "| ic_weight", ICW, flush=True)

# ---------------- 数据 ----------------
P = f"data/panel/{args.market}"
meta = pickle.load(open(f"{P}/meta.pkl", "rb"))
dates = pd.DatetimeIndex(meta["dates"])
insts = np.array(meta["insts"])
member = np.load(f"{P}/member.npy")
y_np = np.load(f"{P}/y.npy")
mask_ts_np = np.load(f"{P}/mask_ts.npy")
news_avail = np.load(f"{P}/news_avail.npy")
state_np = np.load(f"{P}/state.npy")
t0 = time.time()
COLS20 = ["RESI5", "WVMA5", "RSQR5", "KLEN", "RSQR10", "CORR5", "CORD5", "CORR10", "ROC60", "RESI10",
          "VSTD5", "RSQR60", "CORR60", "WVMA60", "STD5", "RSQR20", "CORD60", "CORD10", "CORR20", "KLOW"]
_a = np.load(f"{P}/alpha.npy" if args.alpha == "cs" else f"{P}/alpha_ts.npy")
if args.feat20:
    _a = np.ascontiguousarray(_a[:, :, [meta["alpha_cols"].index(c) for c in COLS20]])
F_PRICE = _a.shape[2]
alpha = torch.from_numpy(_a).to(dev)
del _a
static = torch.from_numpy(np.load(f"{P}/static.npy")).to(dev)
y_t = torch.from_numpy(y_np).to(dev)
mask_ts = torch.from_numpy(mask_ts_np).to(dev)
print("数据载入 GPU 用时", round(time.time() - t0, 1), "秒; alpha", tuple(alpha.shape), flush=True)

if IS_REL:
    gnames = [] if "no_factor" in ABL else ["value", "flow"]
elif args.model in ("ngfn", "concat", "concat_cross"):
    gnames = ["value", "flow", "news_att", "news_sent", "news_peer"]
    if "no_factor" in ABL:
        gnames = [g for g in gnames if g not in ("value", "flow")]
    if "no_news" in ABL:
        gnames = [g for g in gnames if not g.startswith("news")]
    if "no_sent" in ABL:
        gnames = [g for g in gnames if g != "news_sent"]
    if "backbone_only" in ABL:
        gnames = []
else:
    gnames = []
gcols = []
for g in gnames:
    cols = list(meta["groups"][g])
    if g == "news_sent" and "sent_gen" in ABL:
        k = cols.index(meta["static_cols"].index("s_evtsent_5"))
        cols[k] = meta["extra"]["s_evtsent_gen_5"]
    gcols.append(torch.tensor(cols, device=dev))
print("因子组:", ["price"] + gnames, flush=True)

S = state_np.shape[1]
npx, nnw = meta["n_price_state"], meta["n_news_state"]
smask = np.ones(S, dtype=np.float32)
if "no_news_state" in ABL or "no_state" in ABL:
    smask[npx:] = 0.0
if "no_price_state" in ABL or "no_state" in ABL:
    smask[:npx] = 0.0
state_t = torch.from_numpy(state_np * smask).to(dev)
price_state_t = torch.from_numpy(state_np[:, :npx]).to(dev)

T = args.T if args.T is not None else (20 if IS_REL else 8)
lab_ok = member & np.isfinite(y_np)
cnt_lab, cnt_mem = lab_ok.sum(1), member.sum(1)


def days_in(a, b, need_label=True):
    c = cnt_lab if need_label else cnt_mem
    idx = np.where((dates >= a) & (dates <= b) & (c >= 20))[0]
    return idx[idx >= T - 1]


train_days, valid_days, test_days = days_in(*TRAIN), days_in(*VALID), days_in(*TEST, need_label=False)
print("交易日数 训练", len(train_days), "验证", len(valid_days), "测试", len(test_days), flush=True)


if IS_REL:
    ind_t = torch.from_numpy(np.load(f"{P}/industry.npy")).long().to(dev)
    GR = {}
    for r in RELS:
        if r in ("event", "mkt"):
            z = np.load(f"{P}/graph_{'事件' if r == 'event' else '行情'}.npz")
            GR[r] = (z["day"], torch.from_numpy(z["i"]).long().to(dev), torch.from_numpy(z["j"]).long().to(dev),
                     torch.from_numpy(z["w"]).to(dev))
            print("关系", r, "边数", len(z["day"]), flush=True)
    pos_t = torch.full((len(insts),), -1, dtype=torch.long, device=dev)


def relations(d, idx):
    n = len(idx)
    out = []
    pos_t.fill_(-1)
    pos_t[idx] = torch.arange(n, device=dev)
    for r in RELS:
        if r == "industry":
            g = ind_t[idx]
            R = ((g.unsqueeze(1) == g.unsqueeze(0)) & (g.unsqueeze(1) >= 0)).float()
            R.fill_diagonal_(0.0)
        else:
            day, ei, ej, ew = GR[r]
            lo, hi = np.searchsorted(day, d - args.win + 1), np.searchsorted(day, d, side="right")
            pi, pj = pos_t[ei[lo:hi]], pos_t[ej[lo:hi]]
            ok = (pi >= 0) & (pj >= 0)
            M = torch.zeros(n, n, device=dev)
            M.index_put_((pi[ok], pj[ok]), ew[lo:hi][ok], accumulate=True)
            R = torch.log1p(M)
        out.append(R)
    return out


def batch(d, need_label=True):
    sel = lab_ok[d] if need_label else member[d]
    idx_np = np.nonzero(sel)[0]
    idx = torch.from_numpy(idx_np).to(dev)
    n = len(idx_np)
    xp = alpha[d - T + 1:d + 1].index_select(1, idx).permute(1, 0, 2).float()
    st = static[d].index_select(0, idx).float()
    xs, ms = [], []
    for g, cols in zip(gnames, gcols):
        xs.append(st[:, cols])
        if g in ("value", "flow"):
            ms.append(mask_ts[d].index_select(0, idx).float())
        else:
            ms.append(torch.full((n,), float(news_avail[d]), device=dev))
    yy = y_t[d].index_select(0, idx) if need_label else None
    return idx_np, xp, xs, ms, state_t[d], price_state_t[d], yy, d


# ---------------- 模型 ----------------
if IS_MASTER:
    sys.path.insert(0, os.path.abspath("examples/benchmarks/MASTER"))
    from master import MASTER
    net = MASTER(d_feat=F_PRICE, d_model=256, t_nhead=4, s_nhead=2, T_dropout_rate=0.5, S_dropout_rate=0.5,
                 gate_input_start_index=F_PRICE, gate_input_end_index=F_PRICE + npx,
                 beta=10.0 if args.market == "csi300" else 5.0).to(dev)
elif IS_REL:
    net = RelGAT(F_PRICE, sum(len(c) for c in gcols), len(RELS), d=DIM, heads=args.heads, dropout=DROP,
                 gate_init=args.gate_init, enc=args.enc, graph="no_graph" not in ABL).to(dev)
else:
    is_ngfn = args.model == "ngfn"
    net = NGFN(F_PRICE, [len(c) for c in gcols], S, npx, d=DIM, heads=args.heads, dropout=DROP,
               backbone=BACKBONE, fusion=FUSION,
               missing_aware=is_ngfn and "no_missing" not in ABL,
               cross=(args.model == "concat_cross") or (is_ngfn and "no_cross" not in ABL),
               tau=args.tau, beta=10.0 if args.market == "csi300" else 5.0, gate_init=args.gate_init).to(dev)
print("参数量", sum(p.numel() for p in net.parameters()), "| T", T, "| 关系", RELS, flush=True)
opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=args.wd)


def forward(b):
    idx_np, xp, xs, ms, st, pst, _, d = b
    if IS_REL:
        xf = torch.cat(xs, -1) if xs else None
        mf = ms[0] if ms else None
        return net(xp, xf, mf, relations(d, torch.from_numpy(idx_np).to(dev)))
    if IS_MASTER:
        x = torch.cat([xp, pst.view(1, 1, -1).expand(xp.shape[0], T, -1)], -1)
        return net(x), None
    return net(xp, xs, ms, st, pst)


def zscore(v):
    return ((v - v.mean()) / (v.std() + 1e-8)).clamp(-3, 3)


def ic_loss(pr, tg):
    pc, tc = pr - pr.mean(), tg - tg.mean()
    return 1.0 - (pc * tc).sum() / (pc.norm() * tc.norm() + 1e-8)


def rank_ic(pr, tg):
    rp = torch.argsort(torch.argsort(pr)).float()
    rt = torch.argsort(torch.argsort(tg)).float()
    rp, rt = rp - rp.mean(), rt - rt.mean()
    return float((rp * rt).sum() / (rp.norm() * rt.norm() + 1e-8))


@torch.no_grad()
def predict(days, need_label=True):
    net.eval()
    preds, ics, gates = [], {}, []
    for d in days:
        b = batch(d, need_label)
        pr, al = forward(b)
        idx_np = b[0]
        mi = pd.MultiIndex.from_arrays([np.repeat(dates[d], len(idx_np)), insts[idx_np]],
                                       names=["datetime", "instrument"])
        preds.append(pd.Series(pr.float().cpu().numpy(), index=mi))
        if al is not None:
            gates.append(pd.DataFrame(al.float().cpu().numpy(), index=mi,
                                      columns=["factor_gate"] if IS_REL else (gnames if al.shape[1] == len(gnames) else ["price"] + gnames)))
        if need_label:
            ics[dates[d]] = rank_ic(pr, b[6])
        else:
            yy = y_t[d].index_select(0, torch.from_numpy(idx_np).to(dev))
            ok = torch.isfinite(yy)
            if ok.sum() >= 20:
                ics[dates[d]] = rank_ic(pr[ok], yy[ok])
    return pd.concat(preds), pd.Series(ics), (pd.concat(gates) if gates else None)


# ---------------- 训练 ----------------
best_ic, best_state, best_ep, bad = -1e9, None, -1, 0
t_start = time.time()
for ep in range(args.epochs):
    net.train()
    losses = []
    for d in np.random.permutation(train_days):
        b = batch(d)
        tg = zscore(b[6])
        if args.shuffle_label:
            tg = tg[torch.randperm(len(tg), device=dev)]
        pr, _ = forward(b)
        loss = F.mse_loss(pr, tg) + ICW * ic_loss(pr, tg)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_value_(net.parameters(), 3.0)
        opt.step()
        losses.append(loss.item())
    _, vic, _ = predict(valid_days)
    v = vic.mean()
    print(f"epoch {ep:02d} 训练损失 {np.mean(losses):.4f} 验证RankIC {v:.4f} ICIR {v / vic.std():.3f} "
          f"用时 {time.time() - t_start:.0f}s", flush=True)
    if args.fixed_epochs:
        best_ic, best_state, best_ep = v, copy.deepcopy(net.state_dict()), ep
        continue
    if v > best_ic:
        best_ic, best_state, best_ep, bad = v, copy.deepcopy(net.state_dict()), ep, 0
    else:
        bad += 1
        if bad >= args.patience:
            break

net.load_state_dict(best_state)
torch.save(best_state, f"results/models/{name}.pt")
vpred, vic, vgate = predict(valid_days)
if IS_REL and RELS:
    print("学到的关系权重 lambda (行: 关系, 列: 注意力头):", dict(zip(RELS, net.rel_lambda.data.cpu().numpy().round(3).tolist())), flush=True)
vpred.to_pickle(f"results/preds/{name}_valid.pkl")
if vgate is not None:
    vgate.astype("float32").to_pickle(f"results/preds/{name}_valid_gate.pkl")
    print("验证期平均门控值:", vgate.mean().round(3).to_dict(), flush=True)

row = {"market": args.market, "model": args.model, "rel": "+".join(RELS),
       "backbone": "-" if IS_MASTER else (args.enc if IS_REL else BACKBONE),
       "fusion": "-" if IS_MASTER else FUSION, "fixed_epochs": args.fixed_epochs,
       "ablation": "+".join(sorted(ABL)), "alpha": args.alpha, "feat20": args.feat20, "tag": args.tag,
       "shuffle_label": args.shuffle_label, "seed": args.seed, "best_epoch": best_ep,
       "RankIC": vic.mean(), "RankICIR": vic.mean() / vic.std(),
       "RankIC_2022": vic[vic.index.year == 2022].mean(), "RankIC_2023": vic[vic.index.year == 2023].mean(),
       "minutes": round((time.time() - t_start) / 60, 1)}
if args.final:
    tpred, tic, tgate = predict(test_days, need_label=False)
    tpred.to_pickle(f"results/preds/{name}_test.pkl")
    if tgate is not None:
        tgate.astype("float32").to_pickle(f"results/preds/{name}_test_gate.pkl")
    row.update({"test_RankIC": tic.mean(), "test_RankICIR": tic.mean() / tic.std(),
                "test_RankIC_2024": tic[tic.index.year == 2024].mean(),
                "test_RankIC_2025": tic[tic.index.year == 2025].mean()})
out = "results/framework_final_v4.csv" if args.final else "results/framework_valid_v4.csv"
pd.DataFrame([row]).to_csv(out, mode="a", header=not os.path.exists(out), index=False)
print("RESULT", row, flush=True)
