"""The apprentice's memory when every direction shares one half-life (the adopted recipe): same mathematics and same hand-written gradient as Memory in apprentice_net.py,
with one D x D table of weights instead of one per pair of directions. S_D = sum over days e <= D - delay of exp(-slow (D - delay - e)) G_e."""
import torch


class Memory(torch.autograd.Function):
    @staticmethod
    def forward(ctx, phi, w, r, slow, alive, delay):
        """phi[b,d,h,p]; w, r[b,d,h]; slow >= 0 (1/day); alive[b,d]"""
        B, D, H, p = phi.shape; w = w * alive[..., None]; pw = phi * w[..., None]
        i, j = torch.triu_indices(p, p, device=phi.device); day = torch.arange(D, device=phi.device, dtype=phi.dtype); lag = day[:, None] - delay - day[None]; K = torch.exp(-slow * lag.clamp(min=0)) * (lag >= 0)
        full = pw.mT @ torch.cat([phi, r[..., None]], -1)                       # [b,d,p,p+1]: G and c together
        G = torch.cat([full[..., i, j], full[..., p]], -1)                      # [b,d,pairs+p]
        Sb = K @ G; S = torch.zeros(B, D, p, p, dtype=phi.dtype, device=phi.device); S[..., j, i] = Sb[..., :len(i)]; S.diagonal(dim1=-2, dim2=-1).add_(1.0)   # only the lower half is read
        L = torch.linalg.cholesky_ex(S).L
        X = torch.linalg.solve_triangular(L, torch.cat([Sb[..., len(i):, None], phi.mT], -1), upper=False); X = torch.linalg.solve_triangular(L.mT, X, upper=True)
        d, U = X[..., 0], X[..., 1:].mT; ctx.save_for_backward(phi, w, r, G, K, lag, d, U); ctx.alive = alive
        return (phi @ d[..., None])[..., 0], (phi * U).sum(-1)

    @staticmethod
    def backward(ctx, g, t):
        phi, w, r, G, K, lag, d, U = ctx.saved_tensors; B, D, H, p = phi.shape; i, j = torch.triu_indices(p, p, device=phi.device); n = len(i)
        l = (U.mT @ g[..., None])[..., 0]; both = U.mT @ (t[..., None] * U); Q = -(l[..., i] * d[..., j] + l[..., j] * d[..., i]) / 2 - both[..., i, j]
        Ql = torch.cat([Q, l], -1); back = K.mT @ Ql; A = torch.zeros(B, D, p, p, dtype=phi.dtype, device=phi.device); A[..., i, j] = back[..., :n]; A[..., j, i] = back[..., :n]; lb = back[..., n:]
        pA = phi @ A; pc = (phi @ lb[..., None])[..., 0]
        dphi = g[..., None] * d[..., None, :] + 2 * t[..., None] * U + 2 * w[..., None] * pA + (w * r)[..., None] * lb[..., None, :]
        dw = ((pA * phi).sum(-1) + r * pc) * ctx.alive[..., None]
        # every pair i < j counts twice in S; the coefficients of b count once
        weight = torch.cat([torch.where(i == j, 1.0, 2.0), torch.ones(p, device=phi.device)]).to(phi.dtype); dslow = -(((K * lag) @ G) * Ql * weight).sum()
        return dphi, dw, w * pc, dslow, None, None
