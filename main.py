import os
import random
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.io import loadmat, savemat
from sklearn import preprocessing
from sklearn.metrics import roc_auc_score

from utils import PCGrad
from spectral import *
from ssn import ssn_get_Q_xonly, segments_to_edge_index
from Postprocess_tools import *
from models import *


def setup_seed(seed: int):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)


class GraphMambaAE(nn.Module):
    def __init__(
        self,
        band: int,
        hidden_dim: int,
        edge_index: torch.Tensor,
        depth: int = 2,
        local_gnn_type: str = "GIN",
        global_model_type: str = "Mamba_Hybrid_Degree",
        dropout: float = 0.0,
        batch_norm: bool = True,
        layer_norm: bool = False,
        inference_runs: int = 5,
        mamba_d_state: int = 16,
        mamba_d_conv: int = 4,
        mamba_expand: int = 1,
        bidirectional: bool = True,
        scan_mode: str = "quad",
        scan_k: int = 8,
        scan_fuse: str = "mean",
    ):
        super().__init__()
        self.register_buffer("edge_index_buf", edge_index)

        self.lin_in_full = nn.Linear(band, hidden_dim)
        self.lin_in_reg = nn.Linear(band, hidden_dim)

        gps_kwargs = dict(
            dim_h=hidden_dim,
            local_gnn_type=local_gnn_type,
            global_model_type=global_model_type,
            num_heads=2,
            dropout=dropout,
            layer_norm=layer_norm,
            batch_norm=batch_norm,
            inference_runs=inference_runs,
            mamba_d_state=mamba_d_state,
            mamba_d_conv=mamba_d_conv,
            mamba_expand=mamba_expand,
            scan_mode=scan_mode,
            scan_k=scan_k,
            scan_fuse=scan_fuse,
        )

        self.enc_full = nn.ModuleList([GPSLayer(**gps_kwargs) for _ in range(depth)])
        self.enc_reg = nn.ModuleList([GPSLayer(**gps_kwargs) for _ in range(depth)])

        self.lin_out = nn.Linear(hidden_dim, band)
        self._batch_cache = None

    def _get_batch_vec(self, N: int, device: torch.device):
        b = self._batch_cache
        if b is None or b.numel() != N or b.device != device:
            self._batch_cache = torch.zeros(N, dtype=torch.long, device=device)
        return self._batch_cache

    def _forward_once(self, x_seg, enc_layers, lin_in, split: str):
        x_node = x_seg[0, :, :, 0].t().contiguous()
        h = lin_in(x_node)

        N = h.size(0)
        batch_vec = self._get_batch_vec(N, h.device)

        b = SimpleBatch(
            x=h,
            edge_index=self.edge_index_buf,
            batch=batch_vec,
            edge_attr=None,
            split=split,
        )

        for layer in enc_layers:
            b = layer(b)

        y = self.lin_out(b.x).t().unsqueeze(0).unsqueeze(-1)
        return y

    def forward(self, x, mask=None):
        if mask is not None:
            rec = self._forward_once(x, self.enc_full, self.lin_in_full, split="train")
            recm = self._forward_once(x * mask, self.enc_reg, self.lin_in_reg, split="train")
            return rec, recm
        r1 = self._forward_once(x, self.enc_full, self.lin_in_full, split="test")
        r2 = self._forward_once(x, self.enc_reg, self.lin_in_reg, split="test")
        return (r1 + r2) / 2.0


def bg_soft_weights_from_segment(x, tau=0.07):
    n_pix = x.shape[1]
    if n_pix <= 2:
        return torch.ones(n_pix, device=x.device) / max(1, n_pix)

    mu = x.median(dim=1, keepdim=True).values
    dist_euc = torch.norm(x - mu, dim=0)
    dist_cos = 1.0 - F.cosine_similarity(x, mu, dim=0)
    dist = 0.5 * (dist_euc / (dist_euc.mean() + 1e-8)) + 0.5 * (dist_cos / (dist_cos.mean() + 1e-8))
    w_bg = F.softmax(-dist / max(tau, 1e-6), dim=0)
    return w_bg


def _prepare_segment_index_slices(segments_hw, n_segments: int, device: torch.device):
    if isinstance(segments_hw, torch.Tensor):
        seg_flat = segments_hw.reshape(-1).to(device=device, dtype=torch.long)
    else:
        seg_flat = torch.from_numpy(segments_hw).reshape(-1).to(device=device, dtype=torch.long)

    P = seg_flat.numel()
    pix_idx = torch.arange(P, device=device, dtype=torch.long)

    sort_key = seg_flat * P + pix_idx
    sorted_pos = torch.argsort(sort_key)

    counts = torch.bincount(seg_flat, minlength=n_segments)
    starts = torch.cumsum(counts, dim=0) - counts
    return seg_flat, sorted_pos, starts, counts


def build_banks(data_normalized, Q_pix, segments_hw, device, carl_tau=0.07):
    _, band, H, W = data_normalized.shape
    n_segments = Q_pix.shape[0]
    flat_data = data_normalized.reshape(1, band, -1).squeeze(0)
    P = H * W

    seg_mass = Q_pix.sum(dim=1, keepdim=True) + 1e-8
    Q_seg = Q_pix / seg_mass
    soft_mean = torch.matmul(Q_seg, flat_data.t())
    soft_std = torch.sqrt(
        torch.clamp(torch.matmul(Q_seg, (flat_data**2).t()) - soft_mean**2, min=1e-8)
    )

    mean_bank = torch.zeros((band, n_segments), device=device)
    std_bank = torch.zeros((band, n_segments), device=device)
    min_bank = torch.zeros((band, n_segments), device=device)
    max_bank = torch.zeros((band, n_segments), device=device)

    _, sorted_pos, starts, counts = _prepare_segment_index_slices(segments_hw, n_segments, device)

    for i in range(n_segments):
        c = int(counts[i].item())
        if c == 0:
            mean_bank[:, i] = soft_mean[i]
            std_bank[:, i] = soft_std[i] + 1e-6
            min_bank[:, i] = 0.0
            max_bank[:, i] = 1.0
            continue

        s = int(starts[i].item())
        idx = sorted_pos[s : s + c]

        x = flat_data.index_select(1, idx)
        w_bg = bg_soft_weights_from_segment(x, tau=carl_tau)

        mu = (x * w_bg.unsqueeze(0)).sum(dim=1)
        var = ((x - mu.unsqueeze(1)).pow(2) * w_bg.unsqueeze(0)).sum(dim=1).clamp(min=1e-10)

        mean_bank[:, i] = mu
        std_bank[:, i] = torch.sqrt(var) + 1e-6
        min_bank[:, i], _ = x.min(dim=1)
        max_bank[:, i], _ = x.max(dim=1)

        if c < 5:
            std_bank[:, i] = x.std(dim=1, unbiased=False) + 1e-6

    return (
        mean_bank.unsqueeze(0).unsqueeze(-1),
        std_bank.unsqueeze(0).unsqueeze(-1),
        min_bank.unsqueeze(0).unsqueeze(-1),
        max_bank.unsqueeze(0).unsqueeze(-1),
    )


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    setup_seed(3)

    result_dir = "./Result/GM-HAD"
    os.makedirs(result_dir, exist_ok=True)

    dataset_list = [
        "./data/ABU/abu-beach-2.mat",
        "./data/ABU/abu-beach-4.mat",
        "./data/ABU/abu-urban-2.mat",
        "./data/ABU/abu-urban-3.mat",
        "./data/Salians.mat",
        "./data/WHU/WHU-Hi-River.mat",
    ]

    HYP = {
        "SP_DIV": 110,
        "SP_MIN": 64,
        "SP_ALIGN": 16,
        "PCA_DIM": 3,
        "HIDDEN_DIM": 256,
        "EPOCHS": 60,
        "PATIENCE": 10,
        "LR": 5e-4,
        "WD": 5e-4,
        "NOISE_START": 1.2,
        "NOISE_END": 0.4,
        "MASK_RATIO": 0.01,
    }

    mean_auc, mean_time, fpr95_list = [], [], []

    for fpath in dataset_list:
        if not os.path.exists(fpath):
            print(f"[Warn] File not found: {fpath}")
            continue

        base_name = os.path.splitext(os.path.basename(fpath))[0]
        mat_dt = loadmat(fpath)
        if "map" not in mat_dt or "data" not in mat_dt:
            print(f"[Warn] Missing keys in: {fpath}")
            continue

        gt_map = mat_dt["map"]
        gt_flat = (gt_map > 0).astype(int).flatten()
        gt_2d = (gt_map > 0).astype(np.uint8)

        data_array = mat_dt["data"].astype(np.float32)
        ori_H, ori_W, band = data_array.shape
        torch.cuda.synchronize()
        t0 = time.time()

        scaler = preprocessing.MinMaxScaler()
        data_norm_np = scaler.fit_transform(data_array.reshape(ori_H * ori_W, -1)).reshape(data_array.shape)
        data_norm_np = np.transpose(data_norm_np, (2, 0, 1))
        data_normalized = torch.from_numpy(data_norm_np).float().unsqueeze(0).to(device)

        err_raw_np = rx(data_normalized.squeeze(0).permute(1, 2, 0).detach().cpu().numpy())
        err_raw = torch.from_numpy(err_raw_np.astype(np.float32)).unsqueeze(0).to(device)
        raw01 = norm01(err_raw)

        nspix = max(int((ori_H * ori_W) / HYP["SP_DIV"]), HYP["SP_MIN"])
        nspix = (nspix // HYP["SP_ALIGN"]) * HYP["SP_ALIGN"]
        nspix = max(nspix, HYP["SP_ALIGN"])

        Q_pix, segments_hw = ssn_get_Q_xonly(data_normalized, nspix, device, HYP["PCA_DIM"])
        n_segments = Q_pix.shape[0]

        edge_index = segments_to_edge_index(segments_hw).to(device)

        data_bank, std_bank, min_bank, max_bank = build_banks(
            data_normalized, Q_pix, segments_hw, device
        )

        model = GraphMambaAE(
            band=band,
            hidden_dim=HYP["HIDDEN_DIM"],
            edge_index=edge_index,
            depth=1,
            local_gnn_type="GIN",
            global_model_type="Mamba_Degree",
            dropout=0.0,
            batch_norm=False,
            layer_norm=True,
            inference_runs=2,
            mamba_d_state=32,
            mamba_d_conv=4,
            mamba_expand=2,
            bidirectional=False,
            scan_mode="single",
            scan_k=8,
            scan_fuse="mean",
        ).to(device)

        optimizer = PCGrad(
            torch.optim.AdamW(
                model.parameters(),
                lr=HYP["LR"],
                betas=(0.9, 0.99),
                weight_decay=HYP["WD"],
            )
        )
        criterion = nn.MSELoss()

        best = float("inf")
        bad = 0
        model.train()
        train_t0 = time.time()

        inputs = data_bank
        k = max(1, int(n_segments * HYP["MASK_RATIO"]))

        for epoch in range(HYP["EPOCHS"]):
            noise_scale = HYP["NOISE_START"] + (HYP["NOISE_END"] - HYP["NOISE_START"]) * (
                epoch / max(1, HYP["EPOCHS"] - 1)
            )

            rand = torch.rand((1, 1, inputs.shape[2], 1), device=device)
            inputs_aug = inputs + noise_scale * (2.0 * rand - 1.0) * std_bank
            inputs_aug = inputs_aug.clamp(min_bank, max_bank)

            mask = torch.ones_like(inputs_aug, device=device)
            masked_idx = torch.randperm(n_segments, device=device)[:k]
            mask[:, :, masked_idx, :] = 0

            target_masked = inputs_aug * mask

            try:
                optimizer.zero_grad(set_to_none=True)
            except TypeError:
                optimizer.zero_grad()
            rec, recm = model(inputs_aug, mask)

            loss_mask = criterion(recm, target_masked)
            loss_full = criterion(rec, target_masked)

            optimizer.pc_backward([loss_mask, loss_full])
            optimizer.step()

            epoch_loss = (loss_mask.detach().item() + loss_full.detach().item())

            if epoch_loss < best - 1e-6:
                best = epoch_loss
                bad = 0
            else:
                bad += 1
                if bad >= HYP["PATIENCE"]:
                    break

        train_time = time.time() - train_t0
        torch.cuda.synchronize()
        cost = time.time() - t0

        model.eval()
        test_t0 = time.time()
        with torch.no_grad():
            decoded_sp = model(data_bank)
            seg_feat = decoded_sp[0, :, :, 0].t()

            real_decoded = torch.matmul(Q_pix.t(), seg_feat).t().reshape(1, band, ori_H, ori_W)
            residual = data_normalized - real_decoded

            residual_sq = residual.pow(2)
            err_mse = residual_sq.mean(dim=1)

            err_rx_np = rx(residual_sq.squeeze(0).permute(1, 2, 0).detach().cpu().numpy())
            err_rx = torch.from_numpy(err_rx_np.astype(np.float32)).unsqueeze(0).to(device)

            mse01 = norm01(err_mse)
            rx01 = norm01(err_rx)

            score0 = entropy_weighted_fusion([mse01, rx01, raw01])
            score0 = norm01(score0)

            score_use = suppress_with_sharpness_gate_v2(
                score0=score0,
                raw01=raw01,
                mse01=mse01,
                Q_pix=Q_pix,
                segments_hw=segments_hw,
                edge_index=edge_index,
                beta=0.8,
                seed_q=0.98,
                grow_q=0.88,
                min_comp_area_frac=0.02,
                suppress_strength=0.8,
                topk_frac=0.005,
                min_sharp_ratio=0.85,
                min_cover=0.05,
                max_cover=0.25,
            )

            mn, mx = score0.min(), score0.max()
            score = ((score_use - mn) / (mx - mn + 1e-8)).clamp(0.0, 1.0)

        test_time = time.time() - test_t0
        cost = train_time + test_time

        det_hw = score.squeeze(0).detach().cpu().numpy()
        score_flat = det_hw.flatten()

        auc = roc_auc_score(gt_flat, score_flat)
        fpr95 = fpr_at_tpr_interpolated(gt_flat, score_flat, target_tpr=0.95)

        mean_auc.append(float(auc))
        mean_time.append(cost)
        fpr95_list.append(float(fpr95))

        savemat(
            os.path.join(result_dir, base_name + ".mat"),
            {
                "det": det_hw.astype(np.float32),
                "gt": gt_2d,
                "ori_H": np.array([ori_H], dtype=np.int32),
                "ori_W": np.array([ori_W], dtype=np.int32),
            },
        )

        print(f"FPR@TPR=0.95: {fpr95}")
        print(f"Dataset: {os.path.basename(fpath)}")
        print(f"AUC: {auc:.4f}")
        print(f"Time Cost: {cost:.2f}s")
        print("-" * 60)

        torch.cuda.empty_cache()

    print("\n" + "=" * 85)
    print("FINAL RESULTS:")
    print("=" * 85)
    print(f"All AUC scores: {[f'{v:.4f}' for v in mean_auc]}")
    print(f"All Time costs: {[f'{t:.2f}s' for t in mean_time]}")
    print(f"All FPR@95TPR: {[f'{v:.4f}' for v in fpr95_list]}")
    print(f"Overall average time cost: {np.mean(mean_time):.2f}s")
    print(f"Overall Mean AUC: {np.mean(mean_auc):.4f}")
    print(f"Overall Mean FPR@95TPR: {np.mean(fpr95_list):.4f}")
    print("=" * 85)


if __name__ == "__main__":
    main()
