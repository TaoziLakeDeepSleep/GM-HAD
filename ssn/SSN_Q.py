from sklearn.decomposition import PCA
import torch
from lib.ssn.ssn import ssn_iter, sparse_ssn_iter


@torch.no_grad()
def ssn_get_Q_xonly(data_normalized, nspix, device, pca_dim=3, use_sparse=True, n_iter=9):
    _, band, H, W = data_normalized.shape
    data_np = data_normalized.squeeze(0).detach().cpu().numpy().reshape(band, -1).T
    pca = PCA(n_components=pca_dim)
    pca_feat = pca.fit_transform(data_np).T.reshape(1, pca_dim, H, W)
    pca_feat = torch.from_numpy(pca_feat).float().to(device)

    grid_y, grid_x = torch.meshgrid(
        torch.linspace(0, 1, H, device=device),
        torch.linspace(0, 1, W, device=device),
        indexing="ij"
    )
    grid = torch.stack([grid_x, grid_y], dim=0).unsqueeze(0)
    pixel_f = torch.cat([pca_feat, grid], dim=1)

    if use_sparse:
        Q = sparse_ssn_iter(pixel_f, nspix, n_iter)
    else:
        Q = ssn_iter(pixel_f, nspix, n_iter)

    Q = Q[0] if isinstance(Q, (tuple, list)) else Q
    if getattr(Q, "is_sparse", False):
        Q = Q.to_dense()
    Q = Q.squeeze(0)

    Q_pix = Q / (Q.sum(dim=0, keepdim=True) + 1e-8)
    temp = 0.9
    Q_pix = Q_pix.clamp(min=1e-12).pow(1.0 / temp)
    Q_pix = Q_pix / (Q_pix.sum(dim=0, keepdim=True) + 1e-8)
    segments_hw = torch.argmax(Q_pix, dim=0).reshape(H, W)
    return Q_pix, segments_hw