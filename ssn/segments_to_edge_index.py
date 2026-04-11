import torch
from torch_geometric.utils import coalesce, remove_self_loops


@torch.no_grad()
def segments_to_edge_index(segments_hw: torch.Tensor) -> torch.Tensor:
    seg = segments_hw.long().cpu()
    H, W = seg.shape

    a = seg[:, :-1].reshape(-1)
    b = seg[:, 1:].reshape(-1)
    m1 = a != b
    e1 = torch.stack([a[m1], b[m1]], dim=0)

    a2 = seg[:-1, :].reshape(-1)
    b2 = seg[1:, :].reshape(-1)
    m2 = a2 != b2
    e2 = torch.stack([a2[m2], b2[m2]], dim=0)

    edge_index = torch.cat([e1, e2], dim=1)
    edge_index = torch.cat([edge_index, edge_index.flip(0)], dim=1)  # 无向：补反向
    edge_index, _ = remove_self_loops(edge_index)

    num_nodes = int(seg.max().item()) + 1

    try:
        edge_index, _ = coalesce(edge_index, None, num_nodes=num_nodes)
    except TypeError:
        edge_index, _ = coalesce(edge_index, None, m=num_nodes, n=num_nodes)

    return edge_index.long()