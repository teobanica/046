"""Check Table 1 values and the proof of Theorem 8.5 (no 4-arm star has
squared norm N = (sin(3pi/7)/sin(pi/7))^2), in exact rational arithmetic."""
from fractions import Fraction as F
from itertools import combinations_with_replacement
import math

cub = lambda t: t**3 - 6 * t**2 + 5 * t - 1
lo, hi = F(50489173, 10**7), F(50489174, 10**7)
print("cubic sign change on bracket:", cub(lo) < 0 < cub(hi))
Nf = (math.sin(3 * math.pi / 7) / math.sin(math.pi / 7)) ** 2
print("N =", Nf, " in bracket:", lo < Nf < hi)

# Table 1
vals = {
    "(5+sqrt13)/2": (5 + 13**0.5) / 2,
    "r(t^3-8t^2+17t-5)": max(x.real for x in __import__("numpy").roots([1, -8, 17, -5]) if abs(x.imag) < 1e-12),
    "(5+sqrt17)/2": (5 + 17**0.5) / 2,
    "3+sqrt3": 3 + 3**0.5,
    "(5+sqrt21)/2": (5 + 21**0.5) / 2,
    "r(t^3-6t^2+5t-1)": max(x.real for x in __import__("numpy").roots([1, -6, 5, -1]) if abs(x.imag) < 1e-12),
    "3+sqrt5": 3 + 5**0.5,
}
for k, v in vals.items():
    print(f"{k:20s} {v:.6f} -> {v:.5f}")


def a_seq(N, L):
    a = [F(0)]
    for _ in range(L):
        a.append(1 / (N * (1 - a[-1])))
    return a


# a_l increases with l and decreases with N: lower bounds at hi, upper at lo
A_hi, A_lo = a_seq(hi, 5), a_seq(lo, 5)
table_lower = [198062, 246979, 263023, 268749, 270854]
table_upper = [198063, 246980, 263024, 268750, 272102]
ok = True
for l in range(1, 6):
    low = A_hi[l] * 10**6
    up = A_lo[l] * 10**6
    print(l, float(low), float(up))
    ok &= table_lower[l - 1] <= low
    if l <= 4:
        ok &= up <= table_upper[l - 1]
c = F(272102, 10**6)
ok &= c < F(1, 2) and c * (1 - c) > F(10**7, 50489173)
# a_inf(N) with N in bracket is below c:
ainf_max = (1 - math.sqrt(1 - 4 / float(lo))) / 2
print("a_inf <= ", ainf_max * 1e6)
print("table bounds valid:", ok)

# quadruple analysis
L = dict(zip([1, 2, 3, 4, 5], table_lower))
U = dict(zip([1, 2, 3, 4, 5], table_upper))
bad = []
below, above = [], []
for q in combinations_with_replacement([1, 2, 3, 4, 5], 4):
    su = sum(U[x] for x in q)
    sl = sum(L[x] for x in q)
    if su < 10**6:
        below.append(q)
    elif sl > 10**6:
        above.append(q)
    else:
        bad.append(q)
print("undecided quadruples:", bad)
leq = lambda p, q: all(x <= y for x, y in zip(p, q))
maxb = [q for q in below if not any(q != p and leq(q, p) for p in below)]
mina = [q for q in above if not any(q != p and leq(p, q) for p in above)]
print("maximal below:", maxb)
print("minimal above:", mina)
