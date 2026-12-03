"""
NGFN v2: 多源异构因子组的状态感知门控网络

结构
  1. 量价主干 (二选一)
       gru    : Alpha158 序列 -> GRU + 时间注意力池化
       master : 调用 MASTER 官方模块: 市场引导的特征门控 + 时间注意力 + 每个时间步的截面注意力 + 时间注意力池化
  2. 因子组编码器: value / flow / news_att / news_sent / news_peer 各一个 MLP
       缺失感知: 组数据缺失时用可学习的"缺失向量"代替
  3. 融合 (二选一)
       residual (默认): z = h_price + sum_k g_k * h_k,  g_k = sigmoid(门控网络(市场状态, h_price, 各组可用标记))
                         各组门控相互独立; 初始约 0.12, 训练初期模型接近主干本身; 缺失的组 g_k = 0
       softmax (v1)   : z = sum_k a_k * h_k, a = softmax(...), 量价组也参与分配 (作为消融保留)
       concat         : 不用门控, 全部拼接后线性映射
  4. 截面交互: 融合后在同一交易日所有股票之间做自注意力 (可关闭)
  5. 输出层
"""
import os
import sys
import torch
import torch.nn as nn

MASTER_DIR = os.path.abspath("examples/benchmarks/MASTER")


class GRUBackbone(nn.Module):
    def __init__(self, f_in, d, dropout):
        super().__init__()
        self.proj = nn.Sequential(nn.Linear(f_in, d), nn.GELU(), nn.Dropout(dropout))
        self.rnn = nn.GRU(d, d, num_layers=1, batch_first=True)
        self.att = nn.Linear(d, 1)
        self.norm = nn.LayerNorm(d)

    def forward(self, x, mkt=None):            # x: [n, T, F]
        h, _ = self.rnn(self.proj(x))
        a = torch.softmax(self.att(h).squeeze(-1), dim=1)
        z = (a.unsqueeze(-1) * h).sum(1) + h[:, -1]
        return self.norm(z)


class MasterBackbone(nn.Module):
    """MASTER (AAAI 2024) 的主干, 去掉最后的输出层, 输出每只股票的表示"""
    def __init__(self, f_in, d, n_mkt, dropout, beta, t_nhead=4, s_nhead=2):
        super().__init__()
        if MASTER_DIR not in sys.path:
            sys.path.insert(0, MASTER_DIR)
        from master import Gate, PositionalEncoding, TAttention, SAttention, TemporalAttention
        self.feature_gate = Gate(n_mkt, f_in, beta=beta)
        self.proj = nn.Linear(f_in, d)
        self.pe = PositionalEncoding(d)
        self.tatt = TAttention(d_model=d, nhead=t_nhead, dropout=dropout)
        self.satt = SAttention(d_model=d, nhead=s_nhead, dropout=dropout)
        self.pool = TemporalAttention(d_model=d)

    def forward(self, x, mkt):                 # x: [n, T, F], mkt: [n_mkt]
        x = x * self.feature_gate(mkt).view(1, 1, -1)
        h = self.satt(self.tatt(self.pe(self.proj(x))))
        return self.pool(h)


class GroupEncoder(nn.Module):
    def __init__(self, f_in, d, dropout):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(f_in, d), nn.GELU(), nn.Dropout(dropout), nn.Linear(d, d))
        self.norm = nn.LayerNorm(d)
        self.missing = nn.Parameter(torch.zeros(d))

    def forward(self, x, m, missing_aware):    # x: [n, f], m: [n] (1=可用)
        h = self.norm(self.net(x))
        if missing_aware:
            m = m.unsqueeze(-1)
            h = m * h + (1.0 - m) * self.missing
        return h


class NGFN(nn.Module):
    def __init__(self, f_price, group_dims, s_dim, n_mkt, d=128, heads=4, dropout=0.2,
                 backbone="gru", fusion="residual", missing_aware=True, cross=True,
                 tau=1.0, beta=5.0, gate_init=-2.0):
        super().__init__()
        self.fusion, self.missing_aware, self.cross, self.tau = fusion, missing_aware, cross, tau
        if backbone == "master":
            self.price = MasterBackbone(f_price, d, n_mkt, dropout, beta)
        else:
            self.price = GRUBackbone(f_price, d, dropout)
        self.groups = nn.ModuleList([GroupEncoder(dim, d, dropout) for dim in group_dims])
        self.E = len(group_dims)                    # 额外因子组个数
        if self.E > 0:
            if fusion == "residual":
                self.gate_net = nn.Sequential(nn.Linear(s_dim + d + self.E, d), nn.GELU(),
                                              nn.Dropout(dropout), nn.Linear(d, self.E))
                nn.init.normal_(self.gate_net[-1].weight, std=0.01)
                nn.init.constant_(self.gate_net[-1].bias, gate_init)
            elif fusion == "softmax":
                K = self.E + 1
                self.state_gate = nn.Sequential(nn.Linear(s_dim, d), nn.GELU(), nn.Dropout(dropout), nn.Linear(d, K))
                self.stock_gate = nn.Linear(d + K, K)
            else:
                self.fuse = nn.Sequential(nn.Linear((self.E + 1) * d, d), nn.GELU(), nn.Dropout(dropout), nn.LayerNorm(d))
        if cross:
            self.attn = nn.MultiheadAttention(d, heads, dropout=dropout, batch_first=True)
            self.norm_a = nn.LayerNorm(d)
            self.ffn = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Dropout(dropout), nn.Linear(2 * d, d))
            self.norm_f = nn.LayerNorm(d)
        self.head = nn.Linear(d, 1)

    def forward(self, xp, xs, ms, state, mkt):
        """xp: [n,T,F]; xs: 各组 [n,f_k]; ms: 各组 [n] 可用标记; state: [S] 全部市场状态; mkt: [n_mkt] 指数量价状态"""
        hp = self.price(xp, mkt)                                       # [n, d]
        n = hp.shape[0]
        gate = None
        if self.E == 0:
            z = hp
        else:
            Hx = torch.stack([enc(x, m, self.missing_aware) for enc, x, m in zip(self.groups, xs, ms)], 1)  # [n,E,d]
            M = torch.stack(list(ms), 1)                                # [n, E]
            if self.fusion == "residual":
                g = torch.sigmoid(self.gate_net(torch.cat([state.view(1, -1).expand(n, -1), hp, M], -1)))
                if self.missing_aware:
                    g = g * M
                z = hp + (g.unsqueeze(-1) * Hx).sum(1)
                gate = g
            elif self.fusion == "softmax":
                H = torch.cat([hp.unsqueeze(1), Hx], 1)
                Mk = torch.cat([torch.ones(n, 1, device=hp.device), M], 1)
                logits = self.state_gate(state).unsqueeze(0) + self.stock_gate(torch.cat([hp, Mk], -1))
                if self.missing_aware:
                    logits = logits.masked_fill(Mk < 0.5, -1e4)
                gate = torch.softmax(logits / self.tau, dim=-1)
                z = (gate.unsqueeze(-1) * H).sum(1)
            else:
                z = self.fuse(torch.cat([hp.unsqueeze(1), Hx], 1).reshape(n, -1))
        if self.cross:
            a, _ = self.attn(z.unsqueeze(0), z.unsqueeze(0), z.unsqueeze(0), need_weights=False)
            z = self.norm_a(z + a.squeeze(0))
            z = self.norm_f(z + self.ffn(z))
        return self.head(z).squeeze(-1), gate


class RelGAT(nn.Module):
    """
    关系先验引导的多源图注意力模型
      1. 量价编码: Alpha158 过去 T 日序列 -> 2 层 LSTM, 取最后时刻隐状态 (与 GATs 的基础编码器一致)
      2. 因子增强: tushare 价值 + 资金流因子 -> MLP, 以门控残差方式加到量价表示上 (门控初始约 0.12)
      3. 关系偏置图注意力: 同一交易日所有股票之间做多头注意力
             score_ij = q_i·k_j / sqrt(dk) + sum_r lambda_{r,h} * R_r[i, j]
         R_r 为关系矩阵 (同行业指示 / 新闻事件共现强度 log(1+w)), lambda 每个注意力头单独学习, 初始化为 0,
         因此训练开始时模型就是普通的全连接图注意力 (相当于 GATs)
      4. 残差 + 前馈 + 输出层
    """
    def __init__(self, f_price, f_fac, n_rel, d=64, heads=4, dropout=0.5, gate_init=-2.0, enc="lstm", graph=True):
        super().__init__()
        self.h, self.dk = heads, d // heads
        self.enc, self.graph = enc, graph
        if enc == "alstm":
            # 与 qlib ALSTM 一致: 输入层 + tanh -> 2 层 GRU -> 时间注意力池化, 与最后时刻拼接
            self.inp = nn.Sequential(nn.Linear(f_price, d), nn.Tanh())
            self.rnn = nn.GRU(d, d, num_layers=2, batch_first=True, dropout=dropout)
            self.att = nn.Sequential(nn.Linear(d, d // 2), nn.Tanh(), nn.Dropout(dropout), nn.Linear(d // 2, 1, bias=False))
            self.pool = nn.Linear(2 * d, d)
        else:
            self.lstm = nn.LSTM(f_price, d, num_layers=2, batch_first=True, dropout=dropout)
        self.use_fac = f_fac > 0
        if self.use_fac:
            self.fac = nn.Sequential(nn.Linear(f_fac, d), nn.GELU(), nn.Dropout(dropout), nn.Linear(d, d), nn.LayerNorm(d))
            self.fac_gate = nn.Linear(2 * d, 1)
            nn.init.normal_(self.fac_gate.weight, std=0.01)
            nn.init.constant_(self.fac_gate.bias, gate_init)
        self.norm0 = nn.LayerNorm(d)
        self.q, self.k, self.v = nn.Linear(d, d), nn.Linear(d, d), nn.Linear(d, d)
        self.o = nn.Linear(d, d)
        self.rel_lambda = nn.Parameter(torch.zeros(max(n_rel, 1), heads))
        self.n_rel = n_rel
        self.drop = nn.Dropout(dropout)
        self.norm1 = nn.LayerNorm(d)
        self.ffn = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Dropout(dropout), nn.Linear(2 * d, d))
        self.norm2 = nn.LayerNorm(d)
        self.head = nn.Linear(d, 1)

    def forward(self, xp, xf, mf, rels):
        """xp: [n,T,F]; xf: [n,f] 因子 (或 None); mf: [n] 因子可用标记; rels: 关系矩阵列表, 每个 [n,n]"""
        if self.enc == "alstm":
            out, _ = self.rnn(self.inp(xp))
            w = torch.softmax(self.att(out).squeeze(-1), dim=1)
            h = self.pool(torch.cat([out[:, -1], (w.unsqueeze(-1) * out).sum(1)], -1))
        else:
            _, (hn, _) = self.lstm(xp)
            h = hn[-1]
        gate = None
        if self.use_fac:
            hf = self.fac(xf) * mf.unsqueeze(-1)
            gate = torch.sigmoid(self.fac_gate(torch.cat([h, hf], -1))) * mf.unsqueeze(-1)
            h = h + gate * hf
        h = self.norm0(h)
        n = h.shape[0]
        if self.graph:
            q = self.q(h).view(n, self.h, self.dk).transpose(0, 1)      # [H, n, dk]
            k = self.k(h).view(n, self.h, self.dk).transpose(0, 1)
            v = self.v(h).view(n, self.h, self.dk).transpose(0, 1)
            s = q @ k.transpose(1, 2) / self.dk ** 0.5                 # [H, n, n]
            for r, R in enumerate(rels):
                s = s + self.rel_lambda[r].view(-1, 1, 1) * R.unsqueeze(0)
            a = self.drop(torch.softmax(s, dim=-1))
            z = (a @ v).transpose(0, 1).reshape(n, -1)
            h = self.norm1(h + self.drop(self.o(z)))
        h = self.norm2(h + self.ffn(h))
        return self.head(h).squeeze(-1), gate
