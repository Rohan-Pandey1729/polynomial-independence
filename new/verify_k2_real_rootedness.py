"""Exact certificates for real-rooted independence polynomials of GP(n, 2).

See the README section "Exact real-rootedness check for k = 2" for the proof
of the finite-difference degree bound and the relation to Conjecture 4.1.
"""
from functools import lru_cache
from itertools import product
from math import comb

# Coefficients of z^(5-j) on the right side of the characteristic equation.
COEFFS = (((0, 1),), ((1, 1),), ((1, 1), (2, 2)), ((2, 2), (3, 3)),
          ((3, 1), (4, 1)))
ROWS = ((35, 2), (46, 3), (117, 4), (28, 6), (14, 2))
EXCEPTIONS = (5, 6, 7, 8, 12, 13)


def trace_polynomials(nmax, degree, center):
    """Newton sums in Z[y]/(y^(degree+1)), with x=center+y."""
    weights = [[sum(c*comb(j, k)*center**(j-k) for j, c in row if j >= k)
                for k in range(5)] for row in COEFFS]
    polys = [[0]*(degree+1)]
    for n in range(1, nmax+1):
        a = [0]*(degree+1)
        for j, coeffs in enumerate(weights, 1):
            if j > n:
                break
            if j == n:
                for k, c in enumerate(coeffs):
                    if k <= degree:
                        a[k] += n*c
            else:
                previous = polys[n-j]
                for k, c in enumerate(coeffs):
                    if c:
                        for t in range(degree+1-k):
                            a[k+t] += c*previous[t]
        polys.append(a)
    return polys


def determinant(a):
    """Bareiss fraction-free elimination over the integers, with row exchanges."""
    n = len(a)
    a = [row[:] for row in a]
    previous, sign = 1, 1
    for i in range(n-1):
        if not a[i][i]:
            j = next((j for j in range(i+1, n) if a[j][i]), None)
            if j is None:
                return 0
            a[i], a[j] = a[j], a[i]
            sign = -sign
        pivot = a[i][i]
        for j in range(i+1, n):
            for k in range(i+1, n):
                num = pivot*a[j][k] - a[j][i]*a[i][k]
                assert num % previous == 0
                a[j][k] = num // previous
        previous = pivot
    return sign*a[-1][-1]


def verify_matrix():
    """Grid interpolation certifies the displayed two-variable determinant."""
    states = [v for v in product(range(3), repeat=2) if v != (1, 1)]
    for x in range(9):
        for z in range(9):
            a = [[z*(i == j) for j in range(8)] for i in range(8)]
            for i, (first, second) in enumerate(states):
                for j, (middle, last) in enumerate(states):
                    if second == middle and (first, last) != (2, 2):
                        a[i][j] -= 1 if last == 0 else x
            coeffs = [sum(c*x**k for k,c in row) for row in COEFFS]
            rhs = z**5 - sum(v*z**(4-j) for j,v in enumerate(coeffs))
            assert determinant(a) == z**3*rhs


def verify_log_derivative():
    """Check 5 F_x + z F_z (5 lambda'/lambda) modulo Phi_10 at x=-1."""
    f = [0]*5 + [1]
    fx = [0]*5
    for j,row in enumerate(COEFFS, 1):
        f[5-j] -= sum(c*(-1)**d for d,c in row)
        fx[5-j] -= sum(d*c*(-1)**(d-1) for d,c in row if d)
    result = [5*c for c in fx] + [0]*4
    numerator = [-3, -3, 3, -2]
    for i,fi in enumerate(f):
        for j,c in enumerate(numerator):
            result[i+j] += i*fi*c
    phi = [1, -1, 1, -1, 1]
    for i in range(len(result)-1, 3, -1):
        lead = result[i]
        for j,q in enumerate(phi):
            result[i-4+j] -= lead*q
    assert all(c == 0 for c in result)


def hankel(a, h):
    e = [4**j*c//a[0] for j,c in enumerate(a[:2*h+1])]
    assert all(u*a[0] == 4**j*a[j] for j,u in enumerate(e))
    p = [0]
    for j in range(1, 2*h+1):
        p.append((-1)**(j-1)*(j*e[j] -
                 sum((-1)**(i-1)*p[i]*e[j-i] for i in range(1, j))))
    return determinant([[p[i+j+2] for j in range(h)] for i in range(h)])


def leading_differences(values):
    while values:
        yield values[0]
        values = [b-a for a,b in zip(values, values[1:])]


def verify_rays():
    nmax = max(n+5*h*(h+1) for n,h in ROWS)
    polys = trace_polynomials(nmax, 12, -1)
    for n,h in ROWS:
        bound = h*(h+1)
        values = [hankel(polys[n+5*t], h) for t in range(bound+1)]
        diffs = list(leading_differences(values))
        assert max(diffs) < 0
        print('progression', n, '+5m; size', h, '; max difference', max(diffs))


def homogeneous_eval(a, u, v):
    """v^degree times the value of an ascending coefficient list at u/v."""
    value, power = 0, 1
    for c in reversed(a):
        value = u*value + c*power
        power *= v
    return value


def derivative(a):
    return [i*a[i] for i in range(1, len(a))]


def violates_laguerre(a):
    for _ in range(3):
        b = derivative(a)
        c = derivative(b)
        for v in range(1, 22):
            for u in range(-4*v, 0):
                f = homogeneous_eval(a, u, v)
                g = homogeneous_eval(b, u, v)
                h = homogeneous_eval(c, u, v)
                if g*g < f*h:
                    return True
        a = b
    return False


def verify_graph(n, polynomial):
    """Reconstruct from literal graph edges, encoding coefficients as base-B digits."""
    adjacent = [0]*(2*n)
    for i in range(n):
        for u,v in ((i, (i+1) % n), (i, n+i), (n+i, n+(i+2) % n)):
            adjacent[u] |= 1 << v
            adjacent[v] |= 1 << u
    base = 1 << (2*n+1)

    @lru_cache(None)
    def value(mask):
        if not mask:
            return 1
        bit = mask & -mask
        vertex = bit.bit_length()-1
        remaining = mask ^ bit
        return value(remaining) + base*value(remaining & ~adjacent[vertex])

    assert value((1 << (2*n))-1) == homogeneous_eval(polynomial, base, 1)
    value.cache_clear()


def verify_small():
    polys = trace_polynomials(116, 116, 0)
    exceptional = []
    for n in range(5, 117):
        a = polys[n]
        while a[-1] == 0:
            a.pop()
        if n <= 14:
            verify_graph(n, a)
        if n in EXCEPTIONS:
            signs = [homogeneous_eval(a, u, 500) for u in range(-7500, 1)]
            signs = [s > 0 for s in signs if s]
            changes = sum(s != t for s,t in zip(signs, signs[1:]))
            assert changes == len(a)-1
            exceptional.append((n,changes))
        else:
            assert violates_laguerre(a), n
    print('real-rooted cases (size, degree):', exceptional)


if __name__ == '__main__':
    if not __debug__:
        raise SystemExit("Run this checker with assertions enabled (omit -O or -OO).")
    verify_matrix()
    verify_log_derivative()
    verify_rays()
    verify_small()
    print('All exact checks passed.')
