"""Central unitaries of the star connections (Sections 4, 6, 7).

For m = d-1 the d-star needs a unitary of order (m+1)b whose m x m array of
b x b blocks are sqrt(m-1)/m times unitaries, with border blocks 1/sqrt(m)
times unitaries and a zero corner. We check:
  - Section 4: the quaternionic U for d = 8;
  - Section 6: the even-star construction at the multiplicity in Theorem 6.3,
    with a second Clifford construction for comparison, and the 10-star;
  - Section 7: the two-basis Clifford construction for odd d.
Then the rotated blocks at the center are checked with the trace weights.
"""
import numpy as np

X = np.array([[0, 1], [1, 0]], dtype=complex)
Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
Z = np.array([[1, 0], [0, -1]], dtype=complex)
I2 = np.eye(2, dtype=complex)


def kron(*ms):
    out = np.eye(1, dtype=complex)
    for m in ms:
        out = np.kron(out, m)
    return out


def clifford(g):
    """g pairwise anticommuting self-adjoint unitaries, order 2^ceil((g-1)/2)."""
    if g == 0:
        return [], 1
    h = max(0, -(-(g - 1) // 2))
    gens = []
    for j in range(1, h + 1):
        for T in (X, Y):
            gens.append(kron(*([Z] * (j - 1) + [T] + [I2] * (h - j))))
    gens.append(kron(*([Z] * h)) if h > 0 else np.eye(1, dtype=complex))
    return gens[:g], 2**h


def check_central(blocks, m, b, tol=1e-10):
    """blocks: (m+1) x (m+1) array of b x b blocks; returns (unitary, moduli ok)."""
    U = np.block([[blocks[i][j] for j in range(m + 1)] for i in range(m + 1)])
    unitary = np.allclose(U @ U.conj().T, np.eye((m + 1) * b), atol=tol)
    ok = True
    for i in range(m + 1):
        for j in range(m + 1):
            B = blocks[i][j]
            if i == m and j == m:
                ok &= np.allclose(B, 0)
                continue
            c = (np.sqrt(m - 1) / m) if (i < m and j < m) else 1 / np.sqrt(m)
            ok &= np.allclose(B @ B.conj().T, c**2 * np.eye(b), atol=tol)
    return unitary, ok


def from_Q(Q, m, b):
    """Lemma 6.1: interior sqrt(m-1)/m Q_{j-i}, border 1/sqrt(m)."""
    c = np.sqrt(m - 1) / m
    blocks = [[None] * (m + 1) for _ in range(m + 1)]
    for i in range(m):
        for j in range(m):
            blocks[i][j] = c * Q[(j - i) % m]
        blocks[i][m] = np.eye(b) / np.sqrt(m)
        blocks[m][i] = np.eye(b) / np.sqrt(m)
    blocks[m][m] = np.zeros((b, b))
    return blocks


def quat(a, x, y, z):
    """rho(a + x i + y j + z k) with q = (a + x i) + (y + z i) j."""
    zc, wc = a + 1j * x, y + 1j * z
    return np.array([[zc, wc], [-np.conj(wc), np.conj(zc)]])


def section4():
    m, b = 7, 2
    Q = [None] * 7
    Q[0] = quat(0, 0, 0, -1)
    for t in (1, 2, 3):
        th = 2 * np.pi * (t - 1) / 3
        v = quat(0, np.sqrt(35) / 6 * np.cos(th), np.sqrt(35) / 6 * np.sin(th), 1 / 6)
        Q[t] = v
        Q[-t % 7] = v
    return check_central(from_Q(Q, m, b), m, b)


def simplex_vectors(k):
    """Unit vectors x_t, t in Z_m (m=2k+1), as in Section 6."""
    # centered unit regular simplex with k vertices in e^perp (dimension k-1)
    E = np.eye(k) - np.ones((k, k)) / k  # rows: centered basis vectors, span dim k-1
    U, S, Vt = np.linalg.svd(E)
    coords = E @ Vt[: k - 1].T  # k points in R^{k-1}
    coords /= np.linalg.norm(coords, axis=1, keepdims=True)
    c = 1 / (2 * k)
    m = 2 * k + 1
    x = np.zeros((m, k))
    x[0] = np.r_[-1, np.zeros(k - 1)]
    for a in range(1, k + 1):
        v = np.r_[c, np.sqrt(1 - c * c) * coords[a - 1]]
        x[a] = v
        x[-a % m] = v
    return x


def section6_comparison(d):
    k = (d - 2) // 2
    m = 2 * k + 1
    gens, b = clifford(k)
    x = simplex_vectors(k)
    Q = [sum(x[t, a] * gens[a] for a in range(k)) for t in range(m)]
    return check_central(from_Q(Q, m, b), m, b), b


def section6_small(d):
    """Hurwitz-Radon: Phi(x) = x_1 + i sum_{j>=2} x_j G_{j-1}, needs k-1 generators."""
    k = (d - 2) // 2
    m = 2 * k + 1
    gens, b = clifford(k - 1)
    x = simplex_vectors(k)
    Q = [x[t, 0] * np.eye(b) + 1j * sum((x[t, a] * gens[a - 1] for a in range(1, k)), np.zeros((b, b)))
         for t in range(m)]
    return check_central(from_Q(Q, m, b), m, b), b


def prop64():
    m, b = 9, 2
    us = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]]) / np.sqrt(3)
    Q = [None] * 9
    Q[0] = quat(-1, 0, 0, 0)
    for a in range(1, 5):
        v = quat(1 / 8, *(np.sqrt(63) * us[a - 1] / 8))
        Q[a] = v
        Q[-a % 9] = v
    return check_central(from_Q(Q, m, b), m, b)


def section7(d):
    m = d - 1
    s = m // 2
    # U: nonconstant real Fourier basis, columns paired (k1,k2), then u_*
    i = np.arange(m)
    Ucols, Vcols = [], []
    # V: f_1..f_{s-1} orthonormal basis of zero-sum subspace of R^s
    E = np.eye(s) - np.ones((s, s)) / s
    _, _, Vt = np.linalg.svd(E)
    f = (E @ Vt[: s - 1].T)
    f, _ = np.linalg.qr(f)
    for k in range(1, s):
        Ucols += [np.sqrt(2 / m) * np.cos(2 * np.pi * k * i / m), np.sqrt(2 / m) * np.sin(2 * np.pi * k * i / m)]
        fk = f[:, k - 1]
        Vcols += [np.r_[fk, fk] / np.sqrt(2), np.r_[fk, -fk] / np.sqrt(2)]
    Ucols.append((-1.0) ** i / np.sqrt(m))
    Vcols.append(np.r_[np.ones(s), -np.ones(s)] / np.sqrt(m))
    Um, Vm = np.array(Ucols).T, np.array(Vcols).T
    e = np.ones(m) / np.sqrt(m)
    assert np.allclose(Um.T @ Um, np.eye(m - 1)) and np.allclose(Vm.T @ Vm, np.eye(m - 1))
    assert np.allclose(Um.T @ e, 0) and np.allclose(Vm.T @ e, 0)
    ident = np.allclose((Um**2) @ (Vm**2).T, (m - 1) / m**2)
    gens, b = clifford(m - 1)
    blocks = [[None] * (m + 1) for _ in range(m + 1)]
    for a in range(m):
        for c in range(m):
            blocks[a][c] = sum(Um[a, r] * Vm[c, r] * gens[r] for r in range(m - 1))
        blocks[a][m] = np.eye(b) / np.sqrt(m)
        blocks[m][a] = np.eye(b) / np.sqrt(m)
    blocks[m][m] = np.zeros((b, b))
    return ident, check_central(blocks, m, b), b


def rotated_center_ok(m):
    """Rotation factors at the center: leaves weight 1/sqrt(N), first arm vertex r."""
    N = m * m / (m - 1)
    r = 1 / np.sqrt(m - 1)
    leaf = 1 / np.sqrt(N)
    f_ll = np.sqrt(1 / (leaf * leaf))
    f_la = np.sqrt(1 / (leaf * r))
    return np.isclose(f_ll * np.sqrt(m - 1) / m, 1) and np.isclose(f_la / np.sqrt(m), 1)


if __name__ == "__main__":
    print("Section 4 (d=8):", section4())
    print("Prop 6.4 (d=10):", prop64())
    for d in range(6, 27, 2):
        (u, mod), b = section6_comparison(d)
        (u2, mod2), b2 = section6_small(d)
        assert b2 == 2**((d - 4) // 4)
        print(f"even d={d}: Theorem 6.3 at b={b2}: {u2 and mod2}; "
              f"comparison at b={b}: {u and mod}")
    for d in range(5, 20, 2):  # d >= 21 needs > 2 GB of memory
        ident, (u, mod), b = section7(d)
        print(f"odd d={d}: entrywise identity {ident}, unitary {u}, moduli {mod}, b={b}")
    print("rotation factors cancel:", all(rotated_center_ok(m) for m in range(3, 40)))
