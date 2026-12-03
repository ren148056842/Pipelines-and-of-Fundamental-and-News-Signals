import os, glob, unicodedata
import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

SRCS = ["sina", "eastmoney", "10jqka", "yuncaijing"]
MODELS = {"fin": "yiyanghkust/finbert-tone-chinese", "gen": "IDEA-CCNL/Erlangshen-Roberta-110M-Sentiment"}
norm = lambda s: unicodedata.normalize("NFKC", str(s)).replace(" ", "")
os.makedirs("data/sentiment", exist_ok=True)

M = {}
for k, name in MODELS.items():
    tok = AutoTokenizer.from_pretrained(name)
    mdl = AutoModelForSequenceClassification.from_pretrained(name).to("cuda").half().eval()
    lab = {i: v.lower() for i, v in mdl.config.id2label.items()}
    M[k] = (tok, mdl, lab)

def score(k, texts, bs=512):
    tok, mdl, lab = M[k]
    out = []
    for i in range(0, len(texts), bs):
        enc = tok(texts[i:i + bs], padding=True, truncation=True, max_length=96, return_tensors="pt").to("cuda")
        with torch.no_grad():
            out.append(torch.softmax(mdl(**enc).logits.float(), -1).cpu().numpy())
    P = np.concatenate(out)
    pos = sum(P[:, i] for i, v in lab.items() if "pos" in v)
    neg = sum(P[:, i] for i, v in lab.items() if "neg" in v)
    return pos.astype("float32"), neg.astype("float32")

seen = set()
for f in glob.glob("data/sentiment/*.pkl"):
    seen |= set(pd.read_pickle(f)["key"])
print("已有打分的标题数", len(seen), flush=True)

for src in SRCS:
    for f in sorted(glob.glob(f"data/news/{src}/*.pkl")):
        ym = os.path.basename(f)[:-4]
        out = f"data/sentiment/{src}_{ym}.pkl"
        if os.path.exists(out):
            continue
        try:
            df = pd.read_pickle(f)
        except Exception as e:
            print("跳过(可能正在写入)", f, str(e)[:60], flush=True)
            continue
        title = df["title"].fillna("").map(norm)
        content = df["content"].fillna("").map(norm)
        d = pd.DataFrame({"key": title.where(title.str.len() > 0, content.str[:60]),
                          "text": title.where(title.str.len() >= 6, content.str[:96])})
        d = d[d["key"].str.len() > 0].drop_duplicates("key")
        d = d[~d["key"].isin(seen)].reset_index(drop=True)
        if len(d):
            texts = d["text"].tolist()
            d["fin_pos"], d["fin_neg"] = score("fin", texts)
            gp, gn = score("gen", texts)
            d["s_fin"] = d["fin_pos"] - d["fin_neg"]
            d["s_gen"] = gp - gn
        d.drop(columns=["text"]).to_pickle(out)
        seen |= set(d["key"])
        print(src, ym, "新打分", len(d),
              "fin均值", round(float(d["s_fin"].mean()), 3) if len(d) else "-", flush=True)
print("本轮完成。新闻全部下载完后再运行一次即可补齐。", flush=True)
