import os
import numpy as np
import torch
from scipy.io import savemat

def norm01(x: torch.Tensor):
    xmin = x.min()
    xmax = x.max()
    if xmax > xmin:
        return (x - xmin) / (xmax - xmin)
    else:
        return torch.zeros_like(x)
def _to_long_tensor(x, device):
    if torch.is_tensor(x):
        return x.long().to(device)
    # numpy -> torch
    return torch.from_numpy(x).long().to(device)

def spatial_entropy(map01: torch.Tensor, eps: float = 1e-12):
    if map01.dim() == 3:
        map01 = map01.squeeze(0)
    p = map01.reshape(-1)
    s = p.sum()
    if s.item() <= 0:
        return torch.tensor(0.0, device=map01.device)
    p = p / (s + eps)
    return -(p * (p + eps).log()).sum()

def entropy_weighted_fusion(maps01: list):
    ent = []
    for m in maps01:
        ent.append(spatial_entropy(m))
    ent = torch.stack(ent)
    inv = 1.0 / (ent + 1e-8)
    w = inv / (inv.sum() + 1e-8)
    fused = 0.0
    for i, m in enumerate(maps01):
        fused = fused + w[i] * m
    return fused

@torch.no_grad()
def score_sharpness(map01: torch.Tensor, topk_frac: float = 0.005, eps: float = 1e-8) -> float:
    
    if map01.dim() == 3:
        x = map01.squeeze(0).reshape(-1)
    else:
        x = map01.reshape(-1)
    x = x.clamp(min=0.0)
    k = max(1, int(x.numel() * topk_frac))
    topk_sum = torch.topk(x, k, largest=True).values.sum()
    return float((topk_sum / (x.sum() + eps)).item())


@torch.no_grad()
def suppress_dominant_region_grow_debug(
    score01: torch.Tensor,
    err_raw01: torch.Tensor,
    err_mse01: torch.Tensor,
    Q_pix: torch.Tensor,
    segments_hw: torch.Tensor,
    edge_index: torch.Tensor,
    beta: float = 0.8,
    seed_q: float = 0.97,         
    grow_q: float = 0.90,         
    min_comp_area_frac: float = 0.02,
    suppress_strength: float = 0.7,
    debug: bool = False,
    debug_tag: str = "",
    debug_save_dir: str = "",
    eps: float = 1e-8,
):
    Q_pix = Q_pix.float()
    if score01.dim() == 3: score_hw = score01.squeeze(0).float()
    else: score_hw = score01.float()
    if err_raw01.dim() == 3: raw_hw = err_raw01.squeeze(0).float()
    else: raw_hw = err_raw01.float()
    if err_mse01.dim() == 3: mse_hw = err_mse01.squeeze(0).float()
    else: mse_hw = err_mse01.float()

    H, W = score_hw.shape
    device = score_hw.device
    N = int(Q_pix.shape[0])

    def pix_to_seg(map_hw: torch.Tensor) -> torch.Tensor:
        flat = map_hw.reshape(-1)
        mass = Q_pix.sum(dim=1) + eps
        return (Q_pix @ flat) / mass  # (N,)

    seg_raw = pix_to_seg(raw_hw)
    seg_mse = pix_to_seg(mse_hw)
    seg_dom = seg_raw - beta * seg_mse

    thr_seed = torch.quantile(seg_dom, seed_q)
    thr_grow = torch.quantile(seg_dom, grow_q)
    seeds = seg_dom >= thr_seed
    growable = seg_dom >= thr_grow

    # --- build adjacency list (CPU list for simplicity/debug) ---
    u = edge_index[0].to(device).long()
    v = edge_index[1].to(device).long()
    valid = (u >= 0) & (v >= 0) & (u < N) & (v < N)
    u = u[valid]; v = v[valid]

    adj = [[] for _ in range(N)]
    uu = u.detach().cpu().tolist()
    vv = v.detach().cpu().tolist()
    for a,b in zip(uu, vv):
        adj[a].append(b)

    # --- region growing from seeds through growable nodes ---
    visited = torch.zeros(N, dtype=torch.bool, device=device)
    queue = [i for i in torch.nonzero(seeds, as_tuple=False).squeeze(-1).detach().cpu().tolist()]
    for i in queue:
        visited[i] = True

    while queue:
        cur = queue.pop()
        for nb in adj[cur]:
            if (not visited[nb].item()) and growable[nb].item():
                visited[nb] = True
                queue.append(nb)

    selected_nodes = visited  # grown region

    # --- area filter: only suppress if selected area is large enough ---
    seg_flat = _to_long_tensor(segments_hw.reshape(-1), device)
    seg_area = torch.bincount(seg_flat, minlength=N).float()
    total_area = float(H * W)
    sel_area_frac = float((seg_area[selected_nodes].sum().item()) / total_area)

    if debug:
        print("\n" + "="*60)
        print(f"[DBG] region_grow tag={debug_tag}")
        print(f"[DBG] beta={beta} seed_q={seed_q} grow_q={grow_q} thr_seed={float(thr_seed):.6f} thr_grow={float(thr_grow):.6f}")
        print(f"[DBG] seed_nodes={int(seeds.sum().item())} growable_nodes={int(growable.sum().item())}")
        print(f"[DBG] grown_nodes={int(selected_nodes.sum().item())}/{N} grown_area_frac={sel_area_frac:.4f}")

    if sel_area_frac < min_comp_area_frac:
        if debug:
            print("[DBG] grown area too small -> skip suppression")
        return score01 if score01.dim()==3 else score_hw

    suppress_mask = selected_nodes[seg_flat].reshape(H, W).float()

    score_hw_new = score_hw * (1.0 - suppress_strength * suppress_mask)

    if debug and debug_save_dir:
        os.makedirs(debug_save_dir, exist_ok=True)
        dom_pix = (Q_pix.t() @ seg_dom).reshape(H, W)
        savemat(
            os.path.join(debug_save_dir, f"DBG_GROW_{debug_tag}.mat"),
            {
                "score01_in": score_hw.detach().cpu().numpy().astype(np.float32),
                "raw01": raw_hw.detach().cpu().numpy().astype(np.float32),
                "mse01": mse_hw.detach().cpu().numpy().astype(np.float32),
                "dom_pix": dom_pix.detach().cpu().numpy().astype(np.float32),
                "suppress_mask": suppress_mask.detach().cpu().numpy().astype(np.float32),
                "seg_dom": seg_dom.detach().cpu().numpy().astype(np.float32),
                "thr_seed": np.array([float(thr_seed)], np.float32),
                "thr_grow": np.array([float(thr_grow)], np.float32),
                "grown_area_frac": np.array([sel_area_frac], np.float32),
            }
        )
        if debug:
            print(f"[DBG] Saved: {os.path.join(debug_save_dir, f'DBG_GROW_{debug_tag}.mat')}")

    return score_hw_new.unsqueeze(0) if score01.dim()==3 else score_hw_new


@torch.no_grad()
def suppress_with_sharpness_gate_v2(
    score0: torch.Tensor,          # (1,H,W) in [0,1]
    raw01: torch.Tensor,           # (1,H,W) in [0,1]
    mse01: torch.Tensor,           # (1,H,W) in [0,1]
    Q_pix: torch.Tensor,
    segments_hw: torch.Tensor,
    edge_index: torch.Tensor,
    beta: float = 0.8,
    seed_q: float = 0.97,
    grow_q: float = 0.90,
    min_comp_area_frac: float = 0.02,
    suppress_strength: float = 0.7,
    # gate 参数（核心在这）
    topk_frac: float = 0.005,
    min_sharp_ratio: float = 0.85,   
    min_cover: float = 0.05,        
    max_cover: float = 0.25,         
    debug: bool = False,
    debug_tag: str = "",
    debug_save_dir: str = "",
):
    score1 = suppress_dominant_region_grow_debug(
        score0,
        err_raw01=raw01,
        err_mse01=mse01,
        Q_pix=Q_pix,
        segments_hw=segments_hw,
        edge_index=edge_index,
        beta=beta,
        seed_q=seed_q,
        grow_q=grow_q,
        min_comp_area_frac=min_comp_area_frac,
        suppress_strength=suppress_strength,
        debug=debug,
        debug_tag=debug_tag,
        debug_save_dir=debug_save_dir,
    )

    diff = (score0 - score1).clamp(min=0.0)
    cover = float((diff > 1e-6).float().mean().item())

    sh0 = score_sharpness(score0, topk_frac=topk_frac)
    sh1 = score_sharpness(score1, topk_frac=topk_frac)
    ratio = sh1 / max(sh0, 1e-12)

    accept = (min_cover <= cover <= max_cover) and (ratio >= min_sharp_ratio)

    if debug:
        print(f"[DBG] gateV2 tag={debug_tag} cover={cover:.4f} sharp0={sh0:.4f} sharp1={sh1:.4f} ratio={ratio:.4f} accept={accept}")

    return score1 if accept else score0