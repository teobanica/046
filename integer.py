"""Section 1 checks: the 4x4 rational magic model rho_N = sigma + chi_c + eps.

1. magic unitary axioms, rationality, commuting square and nondegeneracy
   of the square C < C^N, M_4 < C^N (x) M_4, connectivity of the right column;
2. the group <s,t> has order 8;
3. Tannakian sanity check of inner faithfulness: by Banica-Bichon the Hopf
   image of rho has Fix(u^{(x)k}) = {xi : rho(u^{(x)k}) (xi (x) eta) = xi (x) eta}.
   Inside the S_N-fixed vectors (spanned by partition vectors) we compute
   this space and compare its dimension with the S_N^+ value Catalan(k).
"""
import numpy as np
from fractions import Fraction as F
from itertools import product

s = np.array([[1, 0], [0, -1]], dtype=float)
t = np.array([[0, 1], [1, 0]], dtype=float)
p = (np.eye(2) + s) / 2
q = (np.eye(2) + t) / 2


def sigma(N):
    P = np.zeros((N, N, 2, 2))
    blocks = [(0, p), (2, q)]
    for start, e in blocks:
        P[start, start] = e
        P[start + 1, start + 1] = e
        P[start, start + 1] = np.eye(2) - e
        P[start + 1, start] = np.eye(2) - e
    for i in range(4, N):
        P[i, i] = np.eye(2)
    return P


def rho(N):
    """entries P[j,i] = rho(u_ji) in M_4 = M_2 + C + C."""
    S = sigma(N)
    P = np.zeros((N, N, 4, 4))
    c = lambda i: (i + 1) % N  # the N-cycle (1 2 ... N), 0-based
    for j in range(N):
        for i in range(N):
            P[j, i, :2, :2] = S[j, i]
            P[j, i, 2, 2] = 1.0 if j == c(i) else 0.0
            P[j, i, 3, 3] = 1.0 if j == i else 0.0
    return P


def check_magic(P):
    N, K = P.shape[0], P.shape[2]
    ok = True
    for j in range(N):
        for i in range(N):
            X = P[j, i]
            ok &= np.allclose(X, X.T) and np.allclose(X @ X, X)
    for j in range(N):
        ok &= np.allclose(P[j].sum(0), np.eye(K))
        ok &= np.allclose(P[:, j].sum(0), np.eye(K))
        for i in range(N):
            for l in range(N):
                if i != l:
                    ok &= np.allclose(P[j, i] @ P[j, l], 0)  # row orthogonality
                    ok &= np.allclose(P[i, j] @ P[l, j], 0)  # column orthogonality
    return ok


def check_square(P):
    N, K = P.shape[0], P.shape[2]
    # expectation of image of e_i onto diagonal M_K is (1/N) sum_j P[j,i]
    ok = all(np.allclose(P[:, i].sum(0) / N, np.eye(K) / N) for i in range(N))
    # nondegeneracy: a_i = sum_j x_j P[j,i], then sum_i a_i P[l,i] = x_l
    rng = np.random.default_rng(1)
    x = rng.standard_normal((N, K, K))
    a = [sum(x[j] @ P[j, i] for j in range(N)) for i in range(N)]
    ok &= all(np.allclose(sum(a[i] @ P[l, i] for i in range(N)), x[l]) for l in range(N))
    # rationality: entries in {0, 1/2, 1}
    ok &= np.allclose(2 * P, np.round(2 * P))
    # connectivity of the right column inclusion C^N < C^N (x) M_K
    R = np.array([[round(np.trace(P[j, i])) for i in range(N)] for j in range(N)])
    adj = {("b", i): [("t", j) for j in range(N) if R[j, i]] for i in range(N)}
    for j in range(N):
        adj[("t", j)] = [("b", i) for i in range(N) if R[j, i]]
    seen, stack = {("b", 0)}, [("b", 0)]
    while stack:
        v = stack.pop()
        for w in adj[v]:
            if w not in seen:
                seen.add(w)
                stack.append(w)
    return ok, len(seen) == 2 * N


def group_order():
    gens = [s.astype(int), t.astype(int)]
    elems = {tuple(np.eye(2, dtype=int).ravel())}
    frontier = list(elems)
    while frontier:
        new = []
        for e in frontier:
            E = np.array(e).reshape(2, 2)
            for g in gens:
                h = tuple((E @ g).ravel())
                if h not in elems:
                    elems.add(h)
                    new.append(h)
        frontier = new
    return len(elems)


def set_partitions(k):
    def rec(i, blocks):
        if i == k:
            yield [list(b) for b in blocks]
            return
        for b in blocks:
            b.append(i)
            yield from rec(i + 1, blocks)
            b.pop()
        blocks.append([i])
        yield from rec(i + 1, blocks)
        blocks.pop()
    yield from rec(0, [])


def noncrossing(pi):
    lab = {}
    for n, b in enumerate(pi):
        for x in b:
            lab[x] = n
    k = len(lab)
    for a, b, c, d in product(range(k), repeat=4):
        if a < b < c < d and lab[a] == lab[c] != lab[b] == lab[d]:
            return False
    return True


def partition_vector(pi, N, k):
    """xi_pi = sum of e_{i_1} (x) ... (x) e_{i_k} over indices constant on the blocks of pi."""
    v = np.zeros([N] * k)
    for idx in product(range(N), repeat=len(pi)):
        full = [0] * k
        for n, b in enumerate(pi):
            for x in b:
                full[x] = idx[n]
        v[tuple(full)] = 1.0
    return v.ravel()


def apply_W(P, xi, k, b):
    """rho(u^{(x)k}) applied to xi (x) e_b, as array of shape (N^k, K)."""
    N, K = P.shape[0], P.shape[2]
    T = np.zeros([N] * k + [K])
    T[..., b] = xi.reshape([N] * k)
    # W = W_1 W_2 ... W_k, apply W_k first
    for leg in reversed(range(k)):
        # new[..., i_leg, ..., alpha] = sum_{j, beta} P[i, j, alpha, beta] T[..., j, ..., beta]
        T = np.moveaxis(T, leg, 0)
        T = np.einsum("ijab,j...b->i...a", P, T)
        T = np.moveaxis(T, 0, leg)
    return T.reshape(-1, K)


def hopf_fix_dim(P, k):
    N, K = P.shape[0], P.shape[2]
    parts = [pi for pi in set_partitions(k) if len(pi) <= N]
    vecs = [partition_vector(pi, N, k) for pi in parts]
    cols = []
    for v in vecs:
        col = []
        for b in range(K):
            Wv = apply_W(P, v, k, b)
            target = np.zeros_like(Wv)
            target[:, b] = v
            col.append((Wv - target).ravel())
        cols.append(np.concatenate(col))
    A = np.array(cols).T
    rank = np.linalg.matrix_rank(A, tol=1e-8)
    catalan = sum(1 for pi in set_partitions(k) if noncrossing(pi))
    return int(len(parts) - rank), catalan, len(parts)


if __name__ == "__main__":
    print("|<s,t>| =", group_order())
    for N in range(4, 9):
        P = rho(N)
        sq, conn = check_square(P)
        print(f"N={N}: magic {check_magic(P)}, square+rational {sq}, right column connected {conn}")
    print("\nFix(u^k) for the Hopf image: (dim, Catalan(k), dim for S_N = #partitions with <= N blocks)")
    for N, kmax in [(4, 6), (5, 6), (6, 6), (7, 5), (8, 5)]:
        P = rho(N)
        for k in range(1, kmax + 1):
            print(f"  N={N} k={k}:", hopf_fix_dim(P, k))
    print("\nControl: dihedral block replaced by the classical point (1 2), expect the S_N value 15")
    P = rho(5)
    P2 = P.copy()
    # replace sigma part by the classical point (1 2): no quantum part
    for j in range(5):
        for i in range(5):
            perm = {0: 1, 1: 0}
            jj = perm.get(i, i)
            P2[j, i, :2, :2] = np.eye(2) if j == jj else 0
    print("  N=5 classical control k=4:", hopf_fix_dim(P2, 4))
