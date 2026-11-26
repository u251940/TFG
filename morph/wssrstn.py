import torch


# --------------------------------------------------------------------------- #
# Kernels and Sinkhorn
# --------------------------------------------------------------------------- #

def make_kernel(n, eps, device="cpu", dtype=torch.float32, scale=None):
    """1D Gibbs kernel K[i, j] = exp(-(x_i - x_j)^2 / eps) for n pixel centres.

    x_i = i / scale. Pass the SAME scale for both image axes, otherwise a pixel
    step along y and a pixel step along x would count as different distances.
    """
    scale = n if scale is None else scale
    xs = torch.arange(n, device=device, dtype=dtype) / scale
    return torch.exp(-(xs[:, None] - xs[None, :]) ** 2 / eps)


def make_kernels(shape, eps, device="cpu", dtype=torch.float32):
    """Return (Ky, Kx) for an (H, W) image, with equal pixel spacing on both axes."""
    H, W = shape
    s = max(H, W)
    return (make_kernel(H, eps, device, dtype, s),
            make_kernel(W, eps, device, dtype, s))


def get_alpha(N):
    """N + 2 positions from 0 to 1. 0 = first image, 1 = second image."""
    return torch.linspace(0, 1, N + 2)


def sinkhorn(p, q, Ky, Kx, a=None, b=None, iters=100):
    """p, q: (H, W) densities summing to 1. Returns scalings a, b (P is never built).

    The transport plan is P = diag(a) K diag(b); it is not used by morph(), this
    is for distances and for understanding the method.
    """
    Kv = lambda v: Ky @ v @ Kx                    # applies K to an (H, W) image
    a = torch.ones_like(p) if a is None else a
    b = torch.ones_like(q) if b is None else b
    for _ in range(iters):
        a = p / Kv(b).clamp_min(1e-30)
        b = q / Kv(a).clamp_min(1e-30)
    return a, b


# --------------------------------------------------------------------------- #
# Simplex projection
# --------------------------------------------------------------------------- #

def proj_simplex(v):
    """Euclidean projection of an (H, W) tensor onto {q >= 0, sum q = 1}."""
    s = v.flatten()
    u, _ = torch.sort(s, descending=True)
    css = u.cumsum(0) - 1
    k = torch.arange(1, len(u) + 1, device=v.device, dtype=v.dtype)
    rho = (u - css / k > 0).nonzero().max()
    theta = css[rho] / (rho + 1)
    return (s - theta).clamp_min(0).reshape(v.shape)


# --------------------------------------------------------------------------- #
# ADMM pieces
# --------------------------------------------------------------------------- #

def q_step(p1, p2, alpha, center, mu, Ky, Kx, eps, g=None, iters=30):
    """
    argmin_{q in simplex}  (1-alpha) W(p1, q) + alpha W(p2, q) + mu/2 ||q - center||^2

    alpha = 0 gives p1, alpha = 1 gives p2. center = r + u from the ADMM loop.
    Solved on the smoothed dual (Cuturi & Peyre). g: list of two dual potentials
    (warm start). Returns q and the updated g.
    """
    ps, w = (p1, p2), (1 - alpha, alpha)
    if g is None:
        g = [torch.zeros_like(p1), torch.zeros_like(p2)]
    g = [x.detach().clone().requires_grad_(True) for x in g]
    opt = torch.optim.LBFGS(g, lr=1, max_iter=iters, line_search_fn="strong_wolfe")

    def neg_dual():
        opt.zero_grad()
        conj = 0.
        for p, wi, gi in zip(ps, w, g):
            Kb = Ky @ torch.exp(gi / eps) @ Kx
            conj = conj + wi * eps * (p * torch.log(Kb.clamp_min(1e-30))).sum()
        s = -(w[0] * g[0] + w[1] * g[1])
        with torch.no_grad():
            qs = proj_simplex(center + s / mu)
        hstar = (s * qs).sum() - 0.5 * mu * ((qs - center) ** 2).sum()
        loss = conj + hstar
        loss.backward()
        return loss

    opt.step(neg_dual)
    with torch.no_grad():
        q = proj_simplex(center - (w[0] * g[0] + w[1] * g[1]) / mu)
    return q, [x.detach() for x in g]


def constrained_barycenter(p1, p2, alpha, q0, project, mu, eps,
                           kernels=None, g=None, tol=1e-4, max_iter=20):
    """ADMM (Algorithm 1 of the morphing paper). Returns (q, g)."""
    if kernels is None:
        kernels = make_kernels(p1.shape, eps, p1.device, p1.dtype)
    Ky, Kx = kernels
    q, r, u = q0, q0.clone(), torch.zeros_like(q0)
    for _ in range(max_iter):
        q, g = q_step(p1, p2, alpha, r + u, mu, Ky, Kx, eps, g=g)   # barycenter step
        r = project(q - u)                                          # prior step
        u = u + r - q                                               # dual update
        if (q - r).norm() < tol:
            break
    return q, g


def morph(p1, p2, n_frames, project, mu, eps, iters=10, tol=1e-4):
    """Return [p1, frame_1, ..., frame_n, p2]; frame i is the constrained
    barycenter at alpha = i / (n_frames + 1)."""
    kernels = make_kernels(p1.shape, eps, p1.device, p1.dtype)
    frames, q, g = [p1], p1.clone(), None
    for alpha in get_alpha(n_frames)[1:-1].tolist():
        q, g = constrained_barycenter(p1, p2, alpha, q, project, mu, eps,
                                      kernels=kernels, g=g, tol=tol, max_iter=iters)
        frames.append(q)             # q and g warm-start the next frame
    frames.append(p2)
    return frames


# --------------------------------------------------------------------------- #
# Priors
# --------------------------------------------------------------------------- #

def make_project_pca_test(X, k):
    """X: (N, H*W) training images, one per row, each row summing to 1."""
    mean = X.mean(0)
    _, _, Vh = torch.linalg.svd(X - mean, full_matrices=False)
    B = Vh[:k]                                          # (k, H*W) orthonormal basis

    def project(v):
        x = v.flatten() - mean
        return (mean + B.T @ (B @ x)).reshape(v.shape)
    return project

def dct_matrix(n, device, dtype):
    """Orthonormal DCT-II matrix."""
    x = torch.arange(n, device=device, dtype=dtype)
    k = torch.arange(n, device=device, dtype=dtype)[:, None]

    mat = torch.cos(torch.pi / n * (x + 0.5) * k)
    mat[0] *= (1 / n) ** 0.5
    mat[1:] *= (2 / n) ** 0.5
    return mat

def make_dct_projector(k):
    def project(x):
        h, w = x.shape[-2:]  # assumes the last two dimensions are image height and width

        C_h = dct_matrix(h, device=x.device, dtype=x.dtype)
        C_w = dct_matrix(w, device=x.device, dtype=x.dtype)

        coeffs = C_h @ x @ C_w.T

        k = min(1000, coeffs.numel())
        flat = coeffs.flatten()
        indices = torch.topk(flat.abs(), k).indices

        sparse = torch.zeros_like(flat)
        sparse[indices] = flat[indices]
        sparse = sparse.reshape_as(coeffs)

        return C_h.T @ sparse @ C_w
    return project


