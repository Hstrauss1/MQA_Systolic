"""Check causal group boundaries and sample one head against dense attention."""
import numpy as np

from experiment_carry import rectangles


def verify(lengths, kept):
    t = sum(lengths)
    rng = np.random.default_rng(20261215)
    plan = list(rectangles(lengths, kept))
    edges = {x + delta for rect in plan for x in rect for delta in (-1, 0)}
    sampled = sorted(x for x in edges if 0 <= x < t) if t > 512 else list(range(t))
    selected = np.array(sampled)
    q, k, v = [rng.normal(size=(n, 128)).astype(np.float16).astype(np.float32)
               for n in (len(selected), t, t)]
    # Every query must visit exactly one continuous prefix of KV tiles.
    visited = np.zeros(t, dtype=int)
    writes = np.zeros(t, dtype=int)
    m = np.full((len(q), 1), -np.inf, dtype=np.float32)
    z = np.zeros_like(m)
    u = np.zeros_like(q)
    for lo, hi, start, stop in plan:
        assert np.all(visited[lo:hi] == start)
        visited[lo:hi] = stop
        writes[lo:min(stop,hi)] += 1
        ix = (selected >= lo) & (selected < hi)
        x = (q[ix] @ k[start:stop].T) / np.float32(np.sqrt(128))
        x[np.arange(start, stop) > selected[ix, None]] = -np.inf
        high = np.maximum(m[ix], x.max(1, keepdims=True))
        scale = np.exp(m[ix] - high)
        weights = np.exp(x - high)
        u[ix] = scale * u[ix] + weights @ v[start:stop]
        z[ix] = scale * z[ix] + weights.sum(1, keepdims=True)
        m[ix] = high
    assert np.all(visited > np.arange(t)) and np.all(writes == 1)
    dense = (q.astype(float) @ k.astype(float).T) / np.sqrt(128)
    dense[np.arange(t) > selected[:, None]] = -np.inf
    w = np.exp(dense - dense.max(1, keepdims=True))
    reference = (w @ v.astype(float)) / w.sum(1, keepdims=True)
    np.testing.assert_allclose(u/z, reference, rtol=1e-4, atol=1e-4)
    print(f'T={t}, {kept} carry slots, {len(q)} queries, max error {np.max(abs(u/z-reference)):.4g}')


if __name__ == '__main__':
    verify([1], 0)
    verify([65,65,65,64], 19)
    verify([2048]*4, (32*2**20)//(64*130*4))
    verify([512]*16, (8*2**20)//(64*130*4))
