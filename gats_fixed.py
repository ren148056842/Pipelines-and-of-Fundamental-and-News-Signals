"""
修复 qlib pytorch_gats_ts 的跨日期泄漏:
原 DailyBatchSampler 假设样本按日期排列, 但 TSDatasetH 的样本按 (股票, 日期) 排列,
导致每个"批次"实为同一股票的连续多日, 图注意力会看到未来特征。
修复: 按日期分组构造批次 (每批严格为同一交易日的全部股票), 预测结果按原位置写回。
"""
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Sampler
import qlib.contrib.model.pytorch_gats_ts as _G
from qlib.data.dataset.handler import DataHandlerLP


class FixedDailyBatchSampler(Sampler):
    def __init__(self, data_source):
        self.data_source = data_source
        d = data_source.get_index().get_level_values("datetime")
        codes, uniq = pd.factorize(d)
        order = np.argsort(codes, kind="stable")
        counts = np.bincount(codes, minlength=len(uniq))
        groups = np.split(order, np.cumsum(counts)[:-1])
        self.groups = [groups[k] for k in np.argsort(np.asarray(uniq))]

    def __iter__(self):
        for g in self.groups:
            yield g

    def __len__(self):
        return len(self.groups)


_G.DailyBatchSampler = FixedDailyBatchSampler


class GATsFixed(_G.GATs):
    def predict(self, dataset):
        dl_test = dataset.prepare("test", col_set=["feature", "label"], data_key=DataHandlerLP.DK_I)
        dl_test.config(fillna_type="ffill+bfill")
        index = dl_test.get_index()
        out = np.full(len(index), np.nan)
        net = getattr(self, "GAT_model", None) or getattr(self, "model")
        net.eval()
        for g in FixedDailyBatchSampler(dl_test).groups:
            data = torch.from_numpy(np.asarray(dl_test[g])).float()
            with torch.no_grad():
                out[g] = net(data[:, :, 0:-1].to(self.device)).detach().cpu().numpy().reshape(-1)
        return pd.Series(out, index=index)
