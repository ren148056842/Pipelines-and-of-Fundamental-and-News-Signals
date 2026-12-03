import copy
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

import qlib
from qlib.log import get_module_logger

try:
    from qlib.model.base import Model
except Exception:
    class Model:
        pass

try:
    from qlib.data.dataset.handler import DataHandlerLP
except Exception:
    DataHandlerLP = None


class SampleDataset(Dataset):
    def __init__(self, x, y, regime, dates):
        self.x = torch.tensor(x, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32)
        self.regime = torch.tensor(regime, dtype=torch.float32)
        self.dates = np.array(dates)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return self.x[idx], self.y[idx], self.regime[idx], self.dates[idx]


class LocalBranch(nn.Module):
    def __init__(self, d_model, kernel_size=3, dropout=0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(d_model, d_model, kernel_size=kernel_size, padding=kernel_size // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(d_model, d_model, kernel_size=kernel_size, padding=kernel_size // 2),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        x = x.transpose(1, 2)   # [B, D, T]
        x = self.net(x)
        return x.transpose(1, 2)


class RegimeEncoder(nn.Module):
    def __init__(self, regime_dim, d_model, dropout=0.1):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(regime_dim, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
        )

    def forward(self, r):
        return self.mlp(r)


class RegimeRankFormerNet(nn.Module):
    def __init__(
        self,
        d_feat=158,
        d_model=64,
        nhead=4,
        num_layers=2,
        dropout=0.1,
        seq_len=30,
        regime_dim=8,
        use_regime_gate=True,
        use_local_branch=True,
        use_global_branch=True,
    ):
        super().__init__()
        self.seq_len = seq_len
        self.use_regime_gate = use_regime_gate
        self.use_local_branch = use_local_branch
        self.use_global_branch = use_global_branch

        self.input_proj = nn.Linear(d_feat, d_model)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=2 * d_model,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
        )
        self.global_encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
        self.local_encoder = LocalBranch(d_model=d_model, kernel_size=3, dropout=dropout)
        self.regime_encoder = RegimeEncoder(regime_dim=regime_dim, d_model=d_model, dropout=dropout)

        self.gate = nn.Linear(3 * d_model, d_model)
        self.regime_proj = nn.Linear(d_model, d_model)

        self.token_score = nn.Linear(d_model, 1)
        self.head = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, 1),
        )

    def forward(self, x, regime):
        h = self.input_proj(x)  # [B, T, D]

        if self.use_global_branch:
            hg = self.global_encoder(h)
            zg = hg.mean(dim=1)
        else:
            hg = h
            zg = torch.zeros_like(h.mean(dim=1))

        if self.use_local_branch:
            hl = self.local_encoder(h)
            zl = hl.mean(dim=1)
        else:
            hl = h
            zl = torch.zeros_like(h.mean(dim=1))

        zr = self.regime_encoder(regime)

        if self.use_regime_gate:
            g = torch.sigmoid(self.gate(torch.cat([zg, zl, zr], dim=-1)))
            z = g * zg + (1.0 - g) * zl + self.regime_proj(zr)
        else:
            z = 0.5 * (zg + zl) + self.regime_proj(zr)

        score = self.head(z).squeeze(-1)
        token_scores = self.token_score(hg if self.use_global_branch else hl).squeeze(-1)
        return score, token_scores


def pairwise_rank_loss(scores, labels, dates):
    loss_all = []
    unique_dates = pd.unique(dates)
    for d in unique_dates:
        idx = np.where(dates == d)[0]
        if len(idx) < 2:
            continue

        s = scores[idx]
        y = labels[idx]

        diff_s = s.unsqueeze(1) - s.unsqueeze(0)
        diff_y = y.unsqueeze(1) - y.unsqueeze(0)

        mask = diff_y != 0
        if mask.sum() == 0:
            continue

        sign = torch.sign(diff_y[mask])
        loss = F.softplus(-diff_s[mask] * sign).mean()
        loss_all.append(loss)

    if len(loss_all) == 0:
        return scores.new_tensor(0.0)
    return torch.stack(loss_all).mean()


def smooth_loss(token_scores):
    if token_scores.shape[1] < 2:
        return token_scores.new_tensor(0.0)
    return ((token_scores[:, 1:] - token_scores[:, :-1]) ** 2).mean()


class RegimeRankFormerModel(Model):
    def __init__(
        self,
        d_feat=158,
        seq_len=30,
        d_model=64,
        nhead=4,
        num_layers=2,
        dropout=0.1,
        regime_dim=8,
        regime_path="./regime_csi300.csv",
        use_regime_gate=True,
        use_local_branch=True,
        use_global_branch=True,
        use_rank_loss=True,
        rank_weight=0.2,
        smooth_weight=0,
        lr=3e-4,
        weight_decay=1e-4,
        batch_size=256,
        n_epochs=30,
        early_stop=8,
        optimizer="adamw",
        loss="huber",
        GPU=0,
        seed=42,
    ):
        self.logger = get_module_logger("RegimeRankFormer")
        self.d_feat = d_feat
        self.seq_len = seq_len
        self.d_model = d_model
        self.nhead = nhead
        self.num_layers = num_layers
        self.dropout = dropout
        self.regime_dim = regime_dim
        self.regime_path = regime_path

        self.use_regime_gate = use_regime_gate
        self.use_local_branch = use_local_branch
        self.use_global_branch = use_global_branch
        self.use_rank_loss = use_rank_loss

        self.rank_weight = rank_weight
        self.smooth_weight = smooth_weight
        self.lr = lr
        self.weight_decay = weight_decay
        self.batch_size = batch_size
        self.n_epochs = n_epochs
        self.early_stop = early_stop
        self.optimizer_name = optimizer
        self.loss_name = loss
        self.GPU = GPU
        self.seed = seed

        np.random.seed(seed)
        torch.manual_seed(seed)

        if GPU >= 0 and torch.cuda.is_available():
            self.device = torch.device(f"cuda:{GPU}")
        else:
            self.device = torch.device("cpu")

        self.regime_df = pd.read_csv(self.regime_path)
        self.regime_df["datetime"] = pd.to_datetime(self.regime_df["datetime"])
        self.regime_df = self.regime_df.set_index("datetime").sort_index()

        self.model = RegimeRankFormerNet(
            d_feat=self.d_feat,
            d_model=self.d_model,
            nhead=self.nhead,
            num_layers=self.num_layers,
            dropout=self.dropout,
            seq_len=self.seq_len,
            regime_dim=self.regime_dim,
            use_regime_gate=self.use_regime_gate,
            use_local_branch=self.use_local_branch,
            use_global_branch=self.use_global_branch,
        ).to(self.device)

        self.fitted = False

    def _get_df(self, dataset, segment):
        if DataHandlerLP is not None:
            try:
                df = dataset.prepare(segment, col_set=["feature", "label"], data_key=DataHandlerLP.DK_L)
                return df
            except Exception:
                pass
        return dataset.prepare(segment, col_set=["feature", "label"])

    def _split_feat_label(self, df):
        if isinstance(df, (list, tuple)) and len(df) == 2:
            feat_df, label_df = df
            return feat_df, label_df

        if isinstance(df.columns, pd.MultiIndex):
            feat_df = df["feature"]
            label_df = df["label"]
            return feat_df, label_df

        raise ValueError("Unsupported dataset format for RegimeRankFormerModel.")

    def _reshape_feature(self, feat_values):
        n, m = feat_values.shape
        if m == self.seq_len * self.d_feat:
            return feat_values.reshape(n, self.seq_len, self.d_feat)

        if m % self.d_feat == 0:
            seq_len = m // self.d_feat
            return feat_values.reshape(n, seq_len, self.d_feat)

        raise ValueError(f"Cannot reshape feature dimension {m} into [seq_len, d_feat].")

    def _get_regime_array(self, dates):
        dt = pd.to_datetime(pd.Series(dates).astype(str))
        regime = self.regime_df.reindex(dt, method="ffill")
        if regime.isna().any().any():
            regime = regime.fillna(method="bfill")
        return regime.values.astype(np.float32)

    def _prepare_segment(self, dataset, segment):
        df = self._get_df(dataset, segment)
        feat_df, label_df = self._split_feat_label(df)

        x = feat_df.values.astype(np.float32)
        x = self._reshape_feature(x)

        y = label_df.values.squeeze().astype(np.float32)
        dates = feat_df.index.get_level_values(0).astype(str).values
        regime = self._get_regime_array(dates)
        index = feat_df.index

        x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
        y = np.nan_to_num(y, nan=0.0, posinf=0.0, neginf=0.0)
        regime = np.nan_to_num(regime, nan=0.0, posinf=0.0, neginf=0.0)

        mask = np.isfinite(y) & np.isfinite(regime).all(axis=1) & np.isfinite(x).all(axis=(1, 2))
        if mask.sum() == 0:
            raise ValueError(f"No valid samples left in segment={segment} after nan filtering.")

        x = x[mask]
        y = y[mask]
        regime = regime[mask]
        dates = dates[mask]
        index = index[mask]

        return x, y, regime, dates, index

    def _make_loader(self, x, y, regime, dates, shuffle):
        ds = SampleDataset(x, y, regime, dates)
        return DataLoader(ds, batch_size=self.batch_size, shuffle=shuffle, drop_last=False)

    def _loss_fn(self, pred, label):
        if self.loss_name.lower() == "huber":
            return F.huber_loss(pred, label, delta=1.0)
        return F.mse_loss(pred, label)

    def fit(self, dataset, evals_result=dict()):
        train_x, train_y, train_r, train_dates, _ = self._prepare_segment(dataset, "train")
        valid_x, valid_y, valid_r, valid_dates, _ = self._prepare_segment(dataset, "valid")

        train_loader = self._make_loader(train_x, train_y, train_r, train_dates, shuffle=True)
        valid_loader = self._make_loader(valid_x, valid_y, valid_r, valid_dates, shuffle=False)

        if self.optimizer_name.lower() == "adamw":
            optimizer = torch.optim.AdamW(self.model.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        else:
            optimizer = torch.optim.Adam(self.model.parameters(), lr=self.lr, weight_decay=self.weight_decay)

        best_score = np.inf
        best_state = None
        wait = 0

        self.logger.info("training...")
        for epoch in range(self.n_epochs):
            self.model.train()
            tr_losses = []

            for xb, yb, rb, db in train_loader:
                xb = xb.to(self.device)
                yb = yb.to(self.device)
                rb = rb.to(self.device)

                optimizer.zero_grad()
                pred, token_scores = self.model(xb, rb)

                loss_point = self._loss_fn(pred, yb)
                loss_rank = pairwise_rank_loss(pred, yb, np.array(db)) if self.use_rank_loss else pred.new_tensor(0.0)
                loss_smooth = smooth_loss(token_scores) if self.smooth_weight > 0 else pred.new_tensor(0.0)

                loss = loss_point + self.rank_weight * loss_rank + self.smooth_weight * loss_smooth

                if not torch.isfinite(loss):
                    continue

                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 3.0)
                optimizer.step()

                tr_losses.append(loss.item())

            self.model.eval()
            va_losses = []
            with torch.no_grad():
                for xb, yb, rb, db in valid_loader:
                    xb = xb.to(self.device)
                    yb = yb.to(self.device)
                    rb = rb.to(self.device)

                    pred, token_scores = self.model(xb, rb)
                    loss_point = self._loss_fn(pred, yb)
                    loss_rank = pairwise_rank_loss(pred, yb, np.array(db)) if self.use_rank_loss else pred.new_tensor(0.0)
                    loss_smooth = smooth_loss(token_scores) if self.smooth_weight > 0 else pred.new_tensor(0.0)
                    loss = loss_point + self.rank_weight * loss_rank + self.smooth_weight * loss_smooth
                    if torch.isfinite(loss):
                        va_losses.append(loss.item())

            tr_loss = float(np.mean(tr_losses))
            va_loss = float(np.mean(va_losses))
            self.logger.info(f"Epoch {epoch+1}/{self.n_epochs} - train {tr_loss:.6f} valid {va_loss:.6f}")

            if va_loss < best_score:
                best_score = va_loss
                best_state = copy.deepcopy(self.model.state_dict())
                wait = 0
            else:
                wait += 1
                if wait >= self.early_stop:
                    self.logger.info("early stop")
                    break

        if best_state is not None:
            self.model.load_state_dict(best_state)

        self.fitted = True

    def predict(self, dataset, segment="test"):
        if not self.fitted:
            self.logger.warning("model is not fitted yet, using current weights for prediction.")

        x, y, regime, dates, index = self._prepare_segment(dataset, segment)
        loader = self._make_loader(x, y, regime, dates, shuffle=False)

        self.model.eval()
        preds = []
        with torch.no_grad():
            for xb, yb, rb, db in loader:
                xb = xb.to(self.device)
                rb = rb.to(self.device)
                pred, _ = self.model(xb, rb)
                preds.append(pred.detach().cpu().numpy())

        preds = np.concatenate(preds, axis=0)
        return pd.Series(preds, index=index)

    def save(self, filename):
        torch.save(self.model.state_dict(), filename)

    def load(self, filename):
        self.model.load_state_dict(torch.load(filename, map_location=self.device))
        self.fitted = True
