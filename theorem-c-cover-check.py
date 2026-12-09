"""Exact checks for the double-cover commuting square at index 5.04891...
Run with python3 theorem-c-cover-check.py. Requires SymPy.
The rows and columns are ordered (0,0),(0,1),(2,0),(2,1),(4,0),(4,1),
where the second coordinate is the sheet. No floating-point arithmetic is used.
"""
from functools import lru_cache
from itertools import product
from math import prod
import sympy as sp

t = sp.Symbol("t")
field = sp.QQ.alg_field_from_poly(sp.Poly(t**3 - t**2 - 2*t + 1, t), "a")
one, zero = field.one, field.zero
a = field.unit  # The embedding used for positive square roots has a=2*cos(pi/7).
quantum = [zero, one]
for _ in range(6):
    quantum.append(a * quantum[-1] - quantum[-2])
assert quantum[7] == zero


@lru_cache(None)
def factorial(k):
    assert 0 <= k < 7
    return prod(quantum[1:k+1], start=one)


def triangle_squared(i, j, k):
    half = (i + j + k) // 2
    assert (i + j + k) % 2 == 0 and max(i, j, k) <= half <= 5
    return prod((factorial(half - u) for u in (i, j, k)), start=one) / factorial(half + 1)


@lru_cache(None)
def racah_sum(i, j, k, l):
    """The rational part of the 6j symbol { i 2 j ; k 2 l } in doubled labels."""
    lows = [(i+2+j)//2, (i+2+l)//2, (k+2+j)//2, (k+2+l)//2]
    highs = [(i+k+4)//2, (i+j+k+l)//2, (j+l+4)//2]
    total = zero
    for z in range(max(lows), min(5, *highs) + 1):
        denominator = prod((factorial(z-p) for p in lows), start=one)
        denominator *= prod((factorial(p-z) for p in highs), start=one)
        total += (-1)**z * factorial(z+1) / denominator
    return total


def weight(i, k, j):
    return quantum[j+1] * triangle_squared(i, 2, j) * triangle_squared(k, 2, j)


B = sp.Matrix([[0, 1, 0], [1, 1, 1], [0, 1, 1]])
identity, swap, null = sp.eye(2), sp.Matrix([[0, 1], [1, 0]]), sp.zeros(2)
V = sp.BlockMatrix([[null, identity, null], [identity, identity, identity],
                    [null, identity, swap]]).as_explicit()
H = sp.kronecker_product(B, sp.ones(2))
assert V == V.T and H == H.T and V*H == H*V


def label(vertex):
    return 2 * (vertex // 2)


def midpoints(first, second, source, target):
    return [label(v) for v in range(6) if first[source,v] and second[v,target]]


# In the (i,k) block the entry in row j, column l is
# sqrt(weight(i,k,j)*weight(i,k,l))*racah_sum(i,j,k,l).
# Cancel the two outside row square roots to check orthogonality in the cubic field.
blocks = 0
for first, second in [(H, V), (V, H)]:
    for source, target in product(range(6), repeat=2):
        i, k = label(source), label(target)
        rows = midpoints(first, second, source, target)
        cols = midpoints(second, first, source, target)
        assert sorted(rows) == sorted(cols) and len(rows) == len(set(rows))
        assert len(rows) == (B**2)[i//2,k//2]
        for j, l in product(rows, cols):
            assert racah_sum(i,j,k,l) == racah_sum(j,i,l,k)
            # The positive radicand after rotating the cell by 90 degrees.
            scaled = weight(i,k,j) * weight(i,k,l) * quantum[i+1] * quantum[k+1]
            assert scaled == weight(j,l,i) * weight(j,l,k) * quantum[j+1] * quantum[l+1]
        for j, jj in product(rows, repeat=2):
            dot = sum((racah_sum(i,j,k,l) * racah_sum(i,jj,k,l) * weight(i,k,l)
                       for l in cols), start=zero)
            assert dot == (one / weight(i,k,j) if j == jj else zero)
        blocks += 1
assert blocks == 72

walk = V * V.T
assert [(walk**j)[0,1] for j in range(4)] == [0, 0, 0, 2]
assert sp.expand(walk.charpoly(t).as_expr() -
                 (t**3-6*t**2+5*t-1)*(t**3-6*t**2+9*t-1)) == 0

# Fundamental fusion in SU(3) at level 4, by the alcove Pieri rule.
weights = [(p,q) for p in range(5) for q in range(5-p)]
fusion = sp.Matrix([[int(w in ((p+1,q), (p-1,q+1), (p,q-1))) for w in weights]
                    for p,q in weights])
four_steps = (fusion * fusion.T)**2
assert {w: four_steps[0,j] for j,w in enumerate(weights) if four_steps[0,j]} == {
    (0,0): 2, (1,1): 4, (3,0): 1, (0,3): 1, (2,2): 1
}
assert list((B**2)[0,:]) == [1, 1, 1]
print("Verified 72 unitary blocks, the Perron polynomial, leaf distance 6, and both fusion supports.")
