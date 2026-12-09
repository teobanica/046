"""Check the star tables (Tables 3, 4, 5, 6) and Theorem 8.5 of the paper.

Squared norms of stars are computed from the arm-ratio equation
sum_j a_{l_j} = 1, with a_0 = 0, a_{l+1} = 1/(N(1-a_l)), and
a_inf = (1 - sqrt(1-4/N))/2, solved by bisection in high precision.
They are compared with the largest real roots of the polynomials in the
tables, and with the largest eigenvalue of the adjacency matrix for the
finite stars.
"""
from decimal import Decimal as D, getcontext
from fractions import Fraction as F
import numpy as np

getcontext().prec = 60
INF = None


def a_len(l, N):
    if l is INF:
        return (1 - (1 - 4 / N).sqrt()) / 2
    a = D(0)
    for _ in range(l):
        a = 1 / (N * (1 - a))
    return a


def armsum(arms, N):
    return sum(a_len(l, N) for l in arms)


def star_norm2(arms, lo=D("4.0000001"), hi=D(40)):
    # sum of arm ratios is decreasing in N
    f = lambda N: armsum(arms, N) - 1
    for _ in range(250):
        mid = (lo + hi) / 2
        if f(mid) > 0:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def adjacency_norm2(arms):
    n = 1 + sum(arms)
    A = np.zeros((n, n))
    v = 1
    for l in arms:
        prev = 0
        for _ in range(l):
            A[prev, v] = A[v, prev] = 1
            prev = v
            v += 1
    return max(np.linalg.eigvalsh(A)) ** 2


def largest_root(coeffs):
    r = np.roots(coeffs)
    r = [x.real for x in r if abs(x.imag) < 1e-9]
    x = D(repr(float(max(r))))
    # Newton refinement in Decimal
    c = [D(k) for k in coeffs]
    for _ in range(60):
        p = D(0)
        dp = D(0)
        for k in c:
            dp = dp * x + p
            p = p * x + k
        x = x - p / dp
    return x


three = [
    ((1, 2, 6), "4.02642", [1, -9, 27, -31, 12, -1]),
    ((1, 2, INF), "4.07960", [1, -5, 4, -1]),
    ((2, 2, 3), "4.11491", [1, -6, 8, -1]),
    ((1, 3, INF), "4.14790", [1, -7, 14, -9]),
    ((2, 2, 4), "4.17009", [1, -7, 13, -5]),
    ((1, 4, INF), "4.18598", [1, -9, 27, -31, 10, -1]),
    ((2, 2, 5), "4.19869", [1, -7, 12, -1]),
    ((2, 2, 6), "4.21432", [1, -6, 8, -2]),
    ((3, 3, 4), "4.34292", [1, -7, 12, -2]),
    ((3, 3, 5), "4.36234", [1, -9, 26, -27, 8]),
    ((3, 3, 6), "4.37213", [1, -10, 34, -46, 22, -2]),
]
four = [
    ((1, 1, 1, 3), "4.41421", None),  # 3+sqrt2
    ((1, 1, 1, 4), "4.46050", [1, -7, 12, -3]),
    ((1, 1, 1, 5), "4.48119", [1, -8, 18, -10]),
    ((1, 1, 1, 6), "4.49086", [1, -6, 7, -1]),
    ((1, 1, 1, INF), "4.50000", None),
    ((1, 1, 2, 3), "4.65109", [1, -7, 12, -5]),
    ((1, 2, 2, 3), "4.86620", [1, -7, 11, -3]),
    ((1, 2, 3, 3), "4.93543", [1, -7, 11, -4]),
    ((2, 2, 2, 2), "5.00000", None),
    ((2, 2, 2, 3), "5.06443", [1, -7, 10, -1]),
    ((2, 2, 2, 4), "5.08613", [1, -8, 16, -6]),
    ((2, 2, 3, 3), "5.12489", [1, -7, 10, -2]),
    ((2, 2, 4, 4), "5.16425", [1, -8, 16, -7]),
    ((3, 3, 3, 3), "5.23607", None),  # 3+sqrt5
]

print("Tables 3 and 4: arms, table value, computed N, poly root, adjacency check")
for arms, val, poly in three + four:
    N = star_norm2(arms)
    rnd = N.quantize(D("0.00001"))
    pr = largest_root(poly) if poly else None
    adj = adjacency_norm2(arms) if INF not in arms else None
    ok_val = str(rnd) == val
    ok_poly = (pr is None) or abs(pr - N) < D("1e-40")
    ok_adj = (adj is None) or abs(adj - float(N)) < 1e-9
    print(arms, val, str(N)[:12], ok_val, ok_poly, ok_adj,
          "" if pr is None else str(pr)[:12])

print()
print("Extra stars: (1,1,1,2) and 5-arm stars")
for arms in [(1, 1, 1, 2), (1, 1, 1, 1, 1), (1, 1, 1, 1, 2), (1, 1, 1, 1, INF)]:
    print(arms, str(star_norm2(arms))[:14])
print("(5+sqrt13)/2 =", str((5 + D(13).sqrt()) / 2)[:14],
      " 3+sqrt5 =", str(3 + D(5).sqrt())[:14])
print("sup of 3-arm stars (inf,inf,inf):", str(star_norm2((INF, INF, INF)))[:14])
print("sup of 4-arm stars (inf^4):", str(star_norm2((INF,) * 4))[:14])

print()
print("Tables 5, 6: star index (d-1)^2/(d-2)")
for d in range(4, 25):
    q = F((d - 1) ** 2, d - 2)
    N = star_norm2((1,) * (d - 1) + (INF,), hi=D(60))
    print(d, q, f"{float(q):.5f}", abs(N - D(q.numerator) / D(q.denominator)) < D("1e-40"))
