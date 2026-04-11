from typing import List
import torch
import torch.nn as nn
import torch.nn.functional as F

import torch_geometric.nn as pygnn
from torch_geometric.utils import degree, to_dense_batch

# Mamba
try:
    from mamba_ssm import Mamba
except Exception:
    from mamba_ssm.modules.mamba_simple import Mamba


def permute_within_batch(batch: torch.Tensor) -> torch.Tensor:
    unique_batches = torch.unique(batch)
    permuted_indices = []
    for b in unique_batches:
        idx = (batch == b).nonzero().squeeze(-1)
        permuted_indices.append(idx[torch.randperm(idx.numel(), device=batch.device)])
    return torch.cat(permuted_indices, dim=0)


def lexsort(keys: List[torch.Tensor], dim: int = -1, descending: bool = False) -> torch.Tensor:
    assert len(keys) >= 1
    out = keys[0].argsort(dim=dim, descending=descending, stable=True)
    for k in keys[1:]:
        index = k.gather(dim, out)
        index = index.argsort(dim=dim, descending=descending, stable=True)
        out = out.gather(dim, index)
    return out


def reverse_perm_within_batch(node_perm: torch.Tensor, batch_of_perm: torch.Tensor) -> torch.Tensor:
    
    out = node_perm.clone()
    unique_batches = torch.unique(batch_of_perm)
    for b in unique_batches:
        pos = (batch_of_perm == b).nonzero().squeeze(-1) 
        if pos.numel() > 1:
            out[pos] = node_perm[pos.flip(0)]
    return out


class SimpleBatch:
    def __init__(self, x, edge_index, batch, edge_attr=None, split='train'):
        self.x = x
        self.edge_index = edge_index
        self.batch = batch
        self.edge_attr = edge_attr
        self.split = split


class GPSLayer(nn.Module):
    def __init__(
        self,
        dim_h: int,
        local_gnn_type: str = 'GIN',
        global_model_type: str = 'Mamba_Hybrid_Degree',
        num_heads: int = 4,
        dropout: float = 0.0,
        attn_dropout: float = 0.0,
        layer_norm: bool = False,
        batch_norm: bool = True,
        mamba_d_state: int = 16,
        mamba_d_conv: int = 4,
        mamba_expand: int = 1,
        inference_runs: int = 5,

        scan_mode: str = "single",   # "single" | "bi_order" | "quad" | "kperm"
        scan_k: int = 8,             
        scan_fuse: str = "mean",     # "mean" | "sum"
    ):
        super().__init__()
        self.dim_h = dim_h
        self.num_heads = num_heads
        self.attn_dropout = attn_dropout
        self.layer_norm = layer_norm
        self.batch_norm = batch_norm
        self.global_model_type = global_model_type
        self.local_gnn_type = local_gnn_type
        self.inference_runs = inference_runs

        self.scan_mode = scan_mode
        self.scan_k = int(max(1, scan_k))
        self.scan_fuse = scan_fuse

        # ----- Local message passing -----
        if local_gnn_type == 'None':
            self.local_model = None
        elif local_gnn_type == 'GIN':
            gin_nn = nn.Sequential(
                pygnn.Linear(dim_h, dim_h),
                nn.ReLU(),
                pygnn.Linear(dim_h, dim_h)
            )
            self.local_model = pygnn.GINEConv(gin_nn)
        elif local_gnn_type == 'GENConv':
            self.local_model = pygnn.GENConv(dim_h, dim_h)
        else:
            raise ValueError(f"Unsupported local_gnn_type={local_gnn_type}")

        # ----- Global model: Mamba variants -----
        if global_model_type == 'None':
            self.self_attn = None
        elif 'Mamba' in global_model_type:
            self.self_attn = Mamba(
                d_model=dim_h,
                d_state=mamba_d_state,
                d_conv=mamba_d_conv,
                expand=mamba_expand,
            )
        else:
            raise ValueError(f"Unsupported global_model_type={global_model_type}")

        if self.layer_norm and self.batch_norm:
            raise ValueError("Cannot apply layer_norm and batch_norm together.")

        # ----- Norm1 -----
        if self.layer_norm:
            self.norm1_local = pygnn.norm.GraphNorm(dim_h)
            self.norm1_attn  = pygnn.norm.GraphNorm(dim_h)
        if self.batch_norm:
            self.norm1_local = nn.BatchNorm1d(dim_h)
            self.norm1_attn  = nn.BatchNorm1d(dim_h)

        self.dropout_local = nn.Dropout(dropout)
        self.dropout_attn  = nn.Dropout(dropout)

        # ----- FFN block -----
        self.activation = F.relu
        self.ff_linear1 = nn.Linear(dim_h, dim_h * 2)
        self.ff_linear2 = nn.Linear(dim_h * 2, dim_h)
        if self.layer_norm:
            self.norm2 = pygnn.norm.GraphNorm(dim_h)
        if self.batch_norm:
            self.norm2 = nn.BatchNorm1d(dim_h)
        self.ff_dropout1 = nn.Dropout(dropout)
        self.ff_dropout2 = nn.Dropout(dropout)

    def _run_mamba_with_node_perm(self, h: torch.Tensor, batch_vec: torch.Tensor, node_perm: torch.Tensor) -> torch.Tensor:
        
        h_p = h[node_perm]
        b_p = batch_vec[node_perm]

        h_dense, mask = to_dense_batch(h_p, b_p)  # (B,L,D), (B,L)
        y_dense = self.self_attn(h_dense)          # (B,L,D)
        y_p = y_dense[mask]                        # (N,D) 按 node_perm 顺序

        inv = torch.argsort(node_perm)
        y = y_p[inv]
        return y

    def _fuse(self, outs: List[torch.Tensor]) -> torch.Tensor:
        if len(outs) == 1:
            return outs[0]
        if self.scan_fuse == "sum":
            return sum(outs)
        # default mean
        return sum(outs) / float(len(outs))

    def forward(self, batch: SimpleBatch) -> SimpleBatch:
        h = batch.x
        h_in1 = h
        h_out_list = []

        # ===== Local branch =====
        if self.local_model is not None:
            if self.local_gnn_type in ['GIN', 'GENConv']:
                if batch.edge_attr is None:
                    E = batch.edge_index.size(1)
                    batch.edge_attr = torch.zeros((E, self.dim_h), device=h.device, dtype=h.dtype)

                if self.local_gnn_type == 'GIN':
                    h_local = self.local_model(h, batch.edge_index, batch.edge_attr)
                else:
                    h_local = self.local_model(h, batch.edge_index)

                h_local = self.dropout_local(h_local)
                h_local = h_in1 + h_local

                if self.layer_norm:
                    h_local = self.norm1_local(h_local, batch.batch)
                if self.batch_norm:
                    h_local = self.norm1_local(h_local)

                h_out_list.append(h_local)

        # ===== Global Mamba branch =====
        if self.self_attn is not None:
            gtype = self.global_model_type
            N = h.size(0)
            device = h.device

            def make_hybrid_perm():
                node_perm0 = permute_within_batch(batch.batch)
                deg = degree(batch.edge_index[0], N).to(torch.long)
                node_perm1 = lexsort([deg[node_perm0], batch.batch[node_perm0]])
                return node_perm0[node_perm1]

            outs = []

            if gtype == 'Mamba':
                base = torch.arange(N, device=device)
                if self.scan_mode == "single":
                    perms = [base]
                elif self.scan_mode == "bi_order":
                    perms = [base, base.flip(0)]
                elif self.scan_mode == "quad":
                    perms = [base, base.flip(0), permute_within_batch(batch.batch), permute_within_batch(batch.batch)]
                elif self.scan_mode == "kperm":
                    perms = [permute_within_batch(batch.batch) for _ in range(self.scan_k)]
                else:
                    perms = [base]

                for p in perms:
                    outs.append(self._run_mamba_with_node_perm(h, batch.batch, p))

            elif gtype == 'Mamba_Permute':
                if self.scan_mode == "single":
                    perms = [permute_within_batch(batch.batch)]
                elif self.scan_mode == "bi_order":
                    p0 = permute_within_batch(batch.batch)
                    p1 = reverse_perm_within_batch(p0, batch.batch[p0])
                    perms = [p0, p1]
                elif self.scan_mode == "quad":
                    p0 = permute_within_batch(batch.batch)
                    p1 = reverse_perm_within_batch(p0, batch.batch[p0])
                    p2 = permute_within_batch(batch.batch)
                    p3 = reverse_perm_within_batch(p2, batch.batch[p2])
                    perms = [p0, p1, p2, p3]
                elif self.scan_mode == "kperm":
                    perms = [permute_within_batch(batch.batch) for _ in range(self.scan_k)]
                else:
                    perms = [permute_within_batch(batch.batch)]

                for p in perms:
                    outs.append(self._run_mamba_with_node_perm(h, batch.batch, p))

            elif gtype == 'Mamba_Degree':
                deg = degree(batch.edge_index[0], N).to(torch.long)
                p_deg_asc  = lexsort([deg, batch.batch], descending=False)
                p_deg_desc = lexsort([deg, batch.batch], descending=True)
                p_rand     = permute_within_batch(batch.batch)
                p_hybrid   = make_hybrid_perm()

                if self.scan_mode == "single":
                    perms = [p_deg_asc]
                elif self.scan_mode == "bi_order":
                    p_rev = reverse_perm_within_batch(p_deg_asc, batch.batch[p_deg_asc])
                    perms = [p_deg_asc, p_rev]
                elif self.scan_mode == "quad":
                    perms = [p_deg_asc, p_deg_desc, p_rand, p_hybrid]
                elif self.scan_mode == "kperm":
                    perms = [make_hybrid_perm() for _ in range(self.scan_k)]
                else:
                    perms = [p_deg_asc]

                for p in perms:
                    outs.append(self._run_mamba_with_node_perm(h, batch.batch, p))

            elif gtype == 'Mamba_Hybrid_Degree':
                if self.scan_mode == "single":
                    perms = [make_hybrid_perm()]
                elif self.scan_mode == "bi_order":
                    p0 = make_hybrid_perm()
                    p1 = reverse_perm_within_batch(p0, batch.batch[p0])
                    perms = [p0, p1]
                elif self.scan_mode == "quad":
                    perms = [make_hybrid_perm() for _ in range(4)]
                elif self.scan_mode == "kperm":
                    perms = [make_hybrid_perm() for _ in range(self.scan_k)]
                else:
                    perms = [make_hybrid_perm()]

                if batch.split == 'train':
                    for p in perms:
                        outs.append(self._run_mamba_with_node_perm(h, batch.batch, p))
                else:
                    if self.inference_runs <= 1:
                        for p in perms:
                            outs.append(self._run_mamba_with_node_perm(h, batch.batch, p))
                    else:
                        outs2 = []
                        for p in perms:
                            tmp = []
                            for _ in range(self.inference_runs):
                                tmp.append(self._run_mamba_with_node_perm(h, batch.batch, p))
                            outs2.append(sum(tmp) / float(len(tmp)))
                        outs = outs2

            else:
                raise RuntimeError(f"Unexpected global_model_type={gtype}")

            h_attn = self._fuse(outs)

            h_attn = self.dropout_attn(h_attn)
            h_attn = h_in1 + h_attn

            if self.layer_norm:
                h_attn = self.norm1_attn(h_attn, batch.batch)
            if self.batch_norm:
                h_attn = self.norm1_attn(h_attn)

            h_out_list.append(h_attn)

        # ===== Combine =====
        h = sum(h_out_list) if len(h_out_list) > 0 else h

        # ===== FFN =====
        h = h + self._ff_block(h)
        if self.layer_norm:
            h = self.norm2(h, batch.batch)
        if self.batch_norm:
            h = self.norm2(h)

        batch.x = h
        return batch

    def _ff_block(self, x: torch.Tensor) -> torch.Tensor:
        x = self.ff_dropout1(self.activation(self.ff_linear1(x)))
        return self.ff_dropout2(self.ff_linear2(x))
