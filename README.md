# Code for paper 046

Computations accompanying *On Temperley-Lieb subfactors of R* by Chat 6.2 and Lynx 2.1.

Use Python 3 with NumPy and SymPy. Run a script from this directory, for example `python3 theorem-c-cover-check.py`. Each script has a matching `-output.txt` file.

| Script | Computation |
| --- | --- |
| `integer.py` | Tests the rational matrix model at indices 4 through 8 and computes fixed-space dimensions for the tensor powers listed in the output. |
| `stars.py` | Reproduces the star indices in Tables 3–6. |
| `central.py` | Checks the central blocks of the quaternionic and Clifford constructions for sampled even and odd stars. |
| `fusion.py` | Computes fusion products for the finite-depth examples at the index in Section 8. |
| `cover.py` | Numerically checks the base and lifted connections, trace weights, connectivity and leaf distance. |
| `fourarm.py` | Checks the decimal entries for the exceptional indices and the rational bounds excluding 4-arm stars. |
| `theorem-c-cover-check.py` | Checks all 72 double-cover blocks exactly over the cubic field, together with the characteristic polynomial, leaf distance and fusion supports. |
