"""Exact checks for the word problems and the 22 frequencies."""
from itertools import product, combinations
from functools import reduce
from fractions import Fraction as F
from math import factorial, isqrt
import sympy as sp

if not __debug__:
    raise RuntimeError("Run without -O. These checks rely on assertions.")

I, X, Y, Z = sp.eye(2), sp.Matrix([[0, 1], [1, 0]]), sp.Matrix([[0, -sp.I], [sp.I, 0]]), sp.diag(1, -1)
P = dict(zip("IXYZ", (I, X, Y, Z)))
Q = sp.Rational
kron = sp.kronecker_product
S = sp.sqrt(2)



def clean(a):
    return a.applyfunc(lambda x: sp.expand(sp.radsimp(x)))


def equal(a, b):
    assert not a.has(sp.Float) and not b.has(sp.Float)
    assert a.shape == b.shape and clean(a - b) == sp.zeros(*a.shape)


def check_words():
    # Normal form s^a r^b. Right multiplying by sr sends (a,b) to (a+1, 1-b).
    def read(w,p):
        a,b = 0,0
        for x in w:
            a,b = (a,b+1) if x == 0 else (1-a,1-b)
        return a,b%p
    for p in range(3,52,2):
        words = [[0]*k+[1]+[0]*(p-1-k)+[1]+[0]*(p-1) for k in range(p)]
        for k,w in enumerate(words):
            assert len(w)==2*p and read(w,p)==(0,2*k%p)
            for j in range(p):
                assert (read(w+words[-j%p],p)==(0,0)) == (j==k)
        for word in product([0,1],repeat=5):
            code = [bit for x in word for bit in [0]*(p-1)+[x]]
            assert (read(code,p)==(0,0)) == (sum(word)%2==0)
            assert len(code)%p==0 and sum(code)%2==sum(word)%2
    for sign in (-1,1):
        u = sp.diag((1-sp.I*sign)/S,(1+sp.I*sign)/S)
        equal((X*u)*(u*X).H,sign*sp.I*Z)
        equal((sp.I*Z).H*X*u,sign*u*X)
    print("Dihedral witnesses, encoded parity and the two exact iZ examples passed.")


def check_full_access():
    """Check the probe counterexample for small primes on every reachable basis state."""
    for p in (3, 5, 7, 11):
        shift = sp.zeros(p)
        for j in range(p):
            shift[(j+1) % p, j] = 1
        pairs = [(sp.eye(2*p), kron(I, shift)), (kron(X, sp.eye(p)), kron(Z, shift))]
        for bit, (u, v) in enumerate(pairs):
            equal(u.H*u, sp.eye(2*p))
            equal(v.H*v, sp.eye(2*p))
            equal(u*v, (-1)**bit*v*u)
            # Unnormalized plus/minus vectors stored in the columns of h.
            h = sp.Matrix([[1, 1], [1, -1]])
            step = sp.diag(v*u, u*v)
            for parity, j in product(range(2), range(p)):
                state = kron(h[:, parity], I[:, parity], sp.eye(p)[:, j])
                k = parity ^ bit
                expected = kron(h[:, k], I[:, k], sp.eye(p)[:, (j+1) % p])
                # Equality up to one global sign is enough.
                assert step*state in (expected, -expected)
                zero_effect = kron(h[:,0]*h[:,0].T/2, I, sp.diag(1,*([0]*(p-1))))
                assert (state.H * zero_effect * state)[0, 0]/2 == int(j == 0 and parity == 0)
    print("Full-access counterexample passed at p = 3, 5, 7, 11 with auxiliary dimension 1.")


def check_frequency_list():
    """Enclose all 4998 values with integer bounds. No transcendental library calls."""
    p = 4999
    assert all(p % j != 0 for j in range(2,isqrt(p)+1))
    ks = [4252,3184,2555,1348,1538,204,376,82,876,4065,3246,4562,2517,
          3032,4852,3646,3160,2717,2799,4674,1386,4078]
    assert len(ks) == 22

    def atan_bounds(n):
        partial = sum(F((-1)**k, (2*k+1)*n**(2*k+1)) for k in range(18))
        return partial, partial + F(1,37*n**37)

    # Machin's identity follows from (5+i)^4 (239-i) having equal
    # positive coordinates and the angle lying in (0,1).
    a,b = atan_bounds(5)
    c,e = atan_bounds(239)
    pi_lo, pi_hi = 16*a-4*e, 16*b-4*c
    B = 10**14
    # Use x = 2*pi_lo*residue/p on [-pi,pi]. Both derivatives are <= 1
    # in modulus. Degree 35 Taylor remainder at |x| < 4 is <= 4^36 / 36!.
    assert 3 < pi_lo < pi_hi < 4
    pi_lo = F(pi_lo*10**19//1,10**19)  # Round downward to shorten rational calculations.
    assert pi_hi-pi_lo + F(4**36, factorial(36)) < F(1,B)
    # Compute the polynomials over the common denominator 35! * h^35.
    h = p*pi_lo.denominator
    den_poly = factorial(35)*h**35
    factors = [(-1)**(n//2)*(factorial(35)//factorial(n))*h**(35-n) for n in range(36)]
    roots = []
    for i in range(p):
        residue = i if 2*i < p else i-p
        num = 2*pi_lo.numerator*residue
        values = [sum(factors[n]*num**n for n in range(k,36,2)) for k in (0,1)]
        # True component times B is between the rounded value minus 1 and plus 2.
        roots.append(tuple(v*B//den_poly for v in values))
    den = (len(ks)*B)**2
    bounds = []
    for j in range(1,p):
        sums = [sum(roots[(j*k)%p][b] for k in ks) for b in (0,1)]
        lo = sum(max(0,abs(s)-2*len(ks))**2 for s in sums)
        hi = sum((abs(s)+2*len(ks))**2 for s in sums)
        assert hi*10**6 < 331993*den
        bounds.append((lo,hi))
    lower = F(max(lo for lo,_ in bounds),den)
    upper = F(max(hi for _,hi in bounds),den)
    peak = [j for j,(_,hi) in enumerate(bounds,1) if hi*lower.denominator >= den*lower.numerator]
    print("4999 prime. All nontrivial rotations below 0.331993. Peak residue candidates",peak)
    print("    maximum between",lower,"and",upper)
    assert F("0.33199263546417") < lower <= upper < F("0.33199263546424")
    assert peak == [1599,3400]
    print("    decimal display",float(lower),float(upper))


if __name__ == "__main__":
    check_words()
    check_full_access()
    check_frequency_list()
    print("Exact checks passed.")
