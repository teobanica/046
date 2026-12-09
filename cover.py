"""Section 8 checks: the SU(2)_5 connection on B via quantum 6j-symbols,
its lift to the double cover (V, H), biunitarity with the trace weights,
the distance between the two lifted leaves, and P_3 dimensions."""
import numpy as np
from itertools import product
from math import sin, pi, sqrt

K = 5  # level, q = exp(i pi/7)
qn = lambda n: sin(n * pi / (K + 2)) / sin(pi / (K + 2))


def qfact(n):
    r = 1.0
    for k in range(1, n + 1):
        r *= qn(k)
    return r


def admissible(a, b, c):  # doubled labels
    return (a + b + c) % 2 == 0 and abs(a - b) <= c <= a + b and a + b + c <= 2 * K


def delta(a, b, c):  # doubled labels
    return sqrt(qfact((a + b - c) // 2) * qfact((a - b + c) // 2) * qfact((-a + b + c) // 2)
                / qfact((a + b + c) // 2 + 1))


def sixj(j1, j2, j3, j4, j5, j6):
    """Racah-Wigner q-6j symbol {j1 j2 j3; j4 j5 j6}, doubled labels."""
    tri = [(j1, j2, j3), (j1, j5, j6), (j4, j2, j6), (j4, j5, j3)]
    if not all(admissible(*t) for t in tri):
        return 0.0
    a = [sum(t) // 2 for t in tri]
    bq = [(j1 + j2 + j4 + j5) // 2, (j2 + j3 + j5 + j6) // 2, (j3 + j1 + j6 + j4) // 2]
    tot = 0.0
    for z in range(max(a), min(bq) + 1):
        den = 1.0
        for x in a:
            den *= qfact(z - x)
        for y in bq:
            den *= qfact(y - z)
        tot += (-1) ** z * qfact(z + 1) / den
    pre = 1.0
    for t in tri:
        pre *= delta(*t)
    return pre * tot


labels = [0, 2, 4]
d = {a: qn(a + 1) for a in range(K + 1)}
Bm = np.array([[1 if admissible(a, 2, b) else 0 for b in labels] for a in labels])
print("B =", Bm.tolist())
N = (sin(3 * pi / 7) / sin(pi / 7)) ** 2
dv = np.array([d[a] for a in labels])
print("B d = sqrt(N) d:", np.allclose(Bm @ dv, sqrt(N) * dv))

# base connection u^{(i,k)}_{jl} = sqrt(d_j d_l) {i 2 j; k 2 l}
def u_base(i, k, j, l):
    return sqrt(d[j] * d[l]) * sixj(i, 2, j, k, 2, l)

ok = True
for i, k in product(labels, repeat=2):
    J = [j for j in labels if admissible(i, 2, j) and admissible(k, 2, j)]
    if not J:
        continue
    M = np.array([[u_base(i, k, j, l) for l in J] for j in J])
    ok &= np.allclose(M @ M.T, np.eye(len(J)))
    # rotated: fixed j,l, entries sqrt(d_i d_k/(d_j d_l)) u^{(i,k)}_{jl}
for j, l in product(labels, repeat=2):
    I = [i for i in labels if admissible(i, 2, j) and admissible(i, 2, l)]
    if not I:
        continue
    M = np.array([[sqrt(d[i] * d[k] / (d[j] * d[l])) * u_base(i, k, j, l) for k in I] for i in I])
    ok &= np.allclose(M @ M.T, np.eye(len(I)))
print("base connection biunitary:", ok)

# ---- double cover ----
# even vertices (r, sheet), odd vertices (c, sheet); vertical edge r-c iff B_rc,
# sheet preserved except on the edge r=4, c=4 where it switches;
# horizontal edge (r,s)-(c,t) iff B_rc, all sheets.
E = [(a, s) for a in labels for s in (0, 1)]
def vert(r, c):  # list of sheet maps for vertical edges: returns dict sheet_r -> sheet_c
    if not admissible(r, 2, c):
        return None
    return {0: 1, 1: 0} if (r == 4 and c == 4) else {0: 0, 1: 1}

def vedge(x, y):  # x even/odd vertex, y the other side
    m = vert(x[0], y[0])
    return m is not None and m[x[1]] == y[1]

def hedge(x, y):
    return admissible(x[0], 2, y[0])

V = np.array([[1 if vedge(x, y) else 0 for y in E] for x in E])
H = np.array([[1 if hedge(x, y) else 0 for y in E] for x in E])
print("V symmetric, H symmetric, VH = HV:", (V == V.T).all(), (H == H.T).all(), (V @ H == H @ V).all())
w = np.array([d[a] for a, s in E])
print("Vw = sqrt(N) w, Hw = 2 sqrt(N) w:", np.allclose(V @ w, sqrt(N) * w), np.allclose(H @ w, 2 * sqrt(N) * w))
print("||V||^2 =", max(abs(np.linalg.eigvals(V))) ** 2, " N =", N)

# trace weights: A (lower left) w, B (lower right) w/(2 sqrtN), C (upper left) w/sqrtN, D (upper right) w/(2N)
tA = {x: d[x[0]] for x in E}
tB = {x: d[x[0]] / (2 * sqrt(N)) for x in E}
tC = {x: d[x[0]] / sqrt(N) for x in E}
tD = {x: d[x[0]] / (2 * N) for x in E}
# compatibility: t_small = Lambda t_big for all 4 inclusions
comp = all(np.isclose(tA[x], sum(tB[y] for y in E if hedge(x, y))) for x in E)  # A<B horizontal
comp &= all(np.isclose(tA[x], sum(tC[y] for y in E if vedge(x, y))) for x in E)  # A<C vertical
comp &= all(np.isclose(tC[y], sum(tD[z] for z in E if hedge(y, z))) for y in E)  # C<D horizontal
comp &= all(np.isclose(tB[y], sum(tD[z] for z in E if vedge(y, z))) for y in E)  # B<D vertical
print("trace vectors compatible:", comp)

# lifted connection: cell (I in A, J in B, Kk in D, L in C), I-J horizontal, J-Kk vertical,
# I-L vertical, L-Kk horizontal; value = base value
ok = True
for I_, Kk in product(E, repeat=2):
    Js = [J for J in E if hedge(I_, J) and vedge(J, Kk)]
    Ls = [L for L in E if vedge(I_, L) and hedge(L, Kk)]
    if not Js and not Ls:
        continue
    if len(Js) != len(Ls):
        ok = False
        continue
    M = np.array([[u_base(I_[0], Kk[0], J[0], L[0]) for L in Ls] for J in Js])
    ok &= np.allclose(M @ M.T, np.eye(len(Js)))
for J, L in product(E, repeat=2):
    Is = [I_ for I_ in E if hedge(I_, J) and vedge(I_, L)]
    Ks = [Kk for Kk in E if vedge(J, Kk) and hedge(L, Kk)]
    if not Is and not Ks:
        continue
    if len(Is) != len(Ks):
        ok = False
        continue
    M = np.array([[sqrt(tA[I_] * tD[Kk] / (tB[J] * tC[L])) * u_base(I_[0], Kk[0], J[0], L[0])
                   for Kk in Ks] for I_ in Is])
    ok &= np.allclose(M @ M.T, np.eye(len(Is)))
print("lifted connection biunitary:", ok)

# connectivity and distance between the two lifts of the even leaf 0
def bfs(adjm, start):
    n = adjm.shape[0]
    dist = {start: 0}
    fr = [start]
    while fr:
        nf = []
        for v in fr:
            for w2 in range(n):
                if adjm[v, w2] and w2 not in dist:
                    dist[w2] = dist[v] + 1
                    nf.append(w2)
        fr = nf
    return dist

n = len(E)
G = np.zeros((2 * n, 2 * n), dtype=int)
G[:n, n:] = V
G[n:, :n] = V.T
dist = bfs(G, E.index((0, 0)))
print("vertical graph connected:", len(dist) == 2 * n,
      " distance between lifts of even leaf 0:", dist[E.index((0, 1))])
T = V @ V.T
a, b = E.index((0, 0)), E.index((0, 1))
print("T_ab, (T^2)_ab, (T^3)_ab:", T[a, b], (T @ T)[a, b], (T @ T @ T)[a, b])
GH = np.zeros((2 * n, 2 * n), dtype=int)
GH[:n, n:] = H
GH[n:, :n] = H.T
print("horizontal graph connected:", len(bfs(GH, 0)) == 2 * n)

# paths of length 3 from the root of B
e1 = np.array([1, 0, 0])
print("e1 B B^t B =", e1 @ Bm @ Bm.T @ Bm, " char poly of BB^t:", np.round(np.poly(Bm @ Bm.T), 8))
