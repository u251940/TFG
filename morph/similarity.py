import torch

def match(fa, fb):                       # (1,C,h,w) each
    C, h, w = fa.shape[1:]
    A = fa.flatten(2).squeeze(0).T       # (N, C)
    B = fb.flatten(2).squeeze(0).T
    sim = A @ B.T                        # (N, N) cosine similarity
    ab = sim.argmax(1)                   # best match in B for each A
    ba = sim.argmax(0)                   # best match in A for each B
    mutual = ba[ab] == torch.arange(len(A), device=A.device)
    return ab, mutual                    # keep only mutual NN as confident matches