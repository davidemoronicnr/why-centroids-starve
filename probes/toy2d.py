"""Blog-like 2-D layouts (the page gives only a qualitative description; all numbers below are my choice)."""
import numpy as np


def layout(name, D=6.0):
    """Returns (centres (G,2), weights (G,), sds (G,), k)."""
    if name == 'two_sizes':          # two blobs of very different sizes, k = 8
        return np.array([[0.0, 0.0], [2.0 * D, 0.0]]), np.array([0.88, 0.12]), np.array([2.0, 0.5]), 8
    if name == 'grid9':              # 3 x 3 grid with heavier corners, k = 10
        c = np.array([[i * D, j * D] for i in range(3) for j in range(3)], float)
        w = np.array([2.0 if (i != 1 and j != 1) else 1.0 for i in range(3) for j in range(3)])
        return c, w / w.sum(), np.ones(9), 10
    if name == 'square5':            # four blobs on a square around a heavier centre blob, k = 5
        c = np.array([[0, 0], [D, D], [D, -D], [-D, D], [-D, -D]], float) / np.sqrt(2) * np.array([1.0, 1.0])
        w = np.array([2.0, 1, 1, 1, 1])
        return c, w / w.sum(), np.ones(5), 5
    if name == 'line5':              # five blobs on a line, lighter middle blob, k = 5
        c = np.array([[i * D, 0.0] for i in range(5)])
        w = np.array([1.0, 1, 0.5, 1, 1])
        return c, w / w.sum(), np.ones(5), 5
    raise ValueError(name)


def sample(name, n, rng, D=6.0):
    c, w, sd, k = layout(name, D)
    comp = rng.choice(len(c), n, p=w)
    return c[comp] + rng.normal(0, 1, (n, 2)) * sd[comp][:, None], comp, k


def occupancy(C, centres):
    """Number of centroids nearest to each blob centre; C (R,k,2) -> (R,G)."""
    a = ((C[:, :, None, :] - centres[None, None, :, :]) ** 2).sum(-1).argmin(-1)
    return (a[..., None] == np.arange(len(centres))).sum(1)
