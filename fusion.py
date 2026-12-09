"""SU(3)_4 and SU(2)_5 fusion checks for Proposition 8.1 and Theorem 8.4."""
from collections import Counter

L = 4
alcove = [(p, q) for p in range(L + 1) for q in range(L + 1) if p + q <= L]


def times_X(obj):  # V_{p,q} (x) V_{1,0}
    out = Counter()
    for (p, q), m in obj.items():
        for r in [(p + 1, q), (p - 1, q + 1), (p, q - 1)]:
            if r in alcove:
                out[r] += m
    return out


def times_Xbar(obj):  # V_{p,q} (x) V_{0,1}: conjugate moves
    out = Counter()
    for (p, q), m in obj.items():
        for r in [(p, q + 1), (p + 1, q - 1), (p - 1, q)]:
            if r in alcove:
                out[r] += m
    return out


one = Counter({(0, 0): 1})
Y = times_Xbar(times_X(one))
Y2 = times_Xbar(times_X(times_Xbar(times_X(one))))
VVbV = times_X(Y)
print("Y =", dict(Y))
print("Y^2 =", dict(Y2))
even = [x for x in alcove if (x[0] - x[1]) % 3 == 0]
print("even simples:", even, " all in Y^2:", all(x in Y2 for x in even))
print("V Vbar V =", dict(VVbV), " dim End =", sum(m * m for m in VVbV.values()),
      " dim End(V Vbar) =", sum(m * m for m in Y.values()))


# SU(2)_5, V_2
def su2(a, b, k=5):
    return [c for c in range(abs(a - b), min(a + b, 2 * k - a - b) + 1, 2)]


def mult(obj, b):
    out = Counter()
    for a, m in obj.items():
        for c in su2(a, b):
            out[c] += m
    return out


V2 = Counter({2: 1})
Y = mult(V2, 2)
V3 = mult(Y, 2)
print("SU(2)_5: V2^2 =", dict(Y), " V2^3 =", dict(V3), " dims", sum(m * m for m in Y.values()),
      sum(m * m for m in V3.values()))
