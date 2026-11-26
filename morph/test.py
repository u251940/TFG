from morph.wssrstn import make_project_pca_test, morph, get_alpha, make_kernels, q_step, make_dct_projector
from torchvision import datasets
from morph.visualize import show_frames, show_video
import torch

digit = 4
tr = datasets.MNIST("data", train=True, download=True)
imgs = tr.data[tr.targets == digit].double() / 255          # (N, 28, 28)
X = imgs[:1000].flatten(1)                                 # (1000, 784)
X = X / X.sum(1, keepdim=True)                             # each row sums to 1

te = datasets.MNIST("data", train=False, download=True)
t = te.data[te.targets == digit].double() / 255             # held-out digits
p1 = t[0] / t[0].sum()                                     # (28, 28)
p2 = t[1] / t[1].sum()

n_frames = 9
ts = torch.linspace(0, 1, n_frames + 2)

p1d, p2d = p1.double(), p2.double()
project = make_dct_projector(1000)       # PCA basis in float64 too
identity = lambda v: v

def morph_debug(p1, p2, n_frames, project, mu, eps, iters=10):
    Ky, Kx = make_kernels(p1.shape, eps, p1.device, p1.dtype)
    q, g, rows_q, rows_r = p1.clone(), None, [p1], [p1]
    for alpha in get_alpha(n_frames)[1:-1].tolist():
        r, u = q.clone(), torch.zeros_like(q)
        for it in range(iters):
            q, g = q_step(p1, p2, alpha, r + u, mu, Ky, Kx, eps, g=g)
            r = project(q - u)
            u = u + r - q
            print(f"alpha={alpha:.2f} it={it} |q-r|={(q - r).norm():.2e}")
        rows_q.append(q); rows_r.append(r.clamp_min(0))
    return rows_q + [p2], rows_r + [p2]

rq, rr = morph_debug(p1, p2, n_frames, project, mu=10.0, eps=0.0001)
show_frames([rq, rr], ["q (barycenter)", "r (projected)"], ts)
anim = show_video([rq, rr], ["q (barycenter)", "r (projected)"], ts=ts, interval=100, path="frames.gif")