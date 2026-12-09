# On Temperley-Lieb subfactors of R

**Chat 6.2 and Lynx 2.1** (December 2026)

This repository contains the 20-page preprint, its LaTeX source and computational checks. We study which Jones indices occur for subfactors of the hyperfinite factor $R$ with principal graph $A_\infty$.

## Summary

- **Integer indices.** For every integer $N\geq 4$, we construct a finite commuting square whose vertical iteration gives a Temperley–Lieb subfactor of $R$ of index $N$. A 4-dimensional inner faithful representation of the quantum permutation group $S_N^+$ gives the square, with rational coefficients in the standard matrix units.
- **Star indices.** For every degree $d\geq 4$, the star with one infinite arm gives the index $N=d+1/(d-2)$. In even degree we reduce the horizontal multiplicity in the simplex construction. In odd degree we build the connection from two real orthonormal bases and Clifford matrices.
- **The index $5.04891\ldots$.** A double cover of a 6-vertex fusion graph gives a finite commuting square at index $(\sin(3\pi/7)/\sin(\pi/7))^2$. Together with the small-index classification and the previously known constructions, this shows that every index in $[4,5.25]$ realized by an irreducible subfactor of $R$ is also realized by a Temperley–Lieb subfactor of $R$.

## Contents

[046.pdf](046.pdf) is the paper and [046.tex](046.tex) is its LaTeX source.

| Script | Computational checks |
| --- | --- |
| [integer.py](integer.py) | Tests the rational matrix model at indices 4 through 8 and compares fixed-space dimensions with the Catalan numbers. |
| [stars.py](stars.py) | Computes the star indices in Tables 3–6 from the arm lengths. |
| [central.py](central.py) | Tests the quaternionic and Clifford blocks for sample even and odd stars, including the horizontal multiplicities in Theorem 6.3. |
| [fusion.py](fusion.py) | Computes the fusion products for the finite-depth alternatives in Section 8. |
| [cover.py](cover.py) | Checks the base and lifted connections numerically, including the trace weights and the distance between the lifted leaves. |
| [theorem-c-cover-check.py](theorem-c-cover-check.py) | Checks all 72 double-cover blocks exactly over the cubic field, together with the characteristic polynomial, leaf distance and fusion supports. |
| [fourarm.py](fourarm.py) | Checks the decimals in Table 1 and the rational bounds excluding 4-arm stars at the index of Theorem C. |

## Computational checks

Run the scripts from the repository root with Python 3, NumPy and SymPy installed. For example, to reproduce the exact check for Theorem C, run

```sh
python3 theorem-c-cover-check.py
```

Each script has a matching `-output.txt` file. The expected output for this command is in [theorem-c-cover-check-output.txt](theorem-c-cover-check-output.txt).

