"""Exact automaton, phase and parity examples. Run with Python 3 and SymPy."""
from itertools import combinations, product, permutations
import sympy as sp

if not __debug__:
    raise RuntimeError("Run without -O so the exact assertions are evaluated.")

Q, I, sqrt, eye, kron = sp.Rational, sp.I, sp.sqrt, sp.eye, sp.kronecker_product
def zero(z):
    if isinstance(z, sp.MatrixBase):
        for entry in z:
            zero(entry)
    else:
        z = sp.expand(z)
        assert z == 0, z


# A single-qubit dihedral representation. For any phase z = exp(i theta),
# |(3*z + conjugate(z))/4|^2 = 1 - 3*sin(theta)^2/4.
ct,st=sp.symbols('ct st',real=True)
v0=sp.Matrix([sqrt(3)/2,Q(1,2)])
rot=sp.diag(ct-I*st,ct+I*st)
def return_prob(M):
    a=(v0.H*M*v0)[0]
    return sp.expand(a*sp.conjugate(a))
zero(return_prob(rot)-ct**2-st**2/4)
zero(return_prob(rot*sp.Matrix([[0,1],[1,0]]))-3*ct**2/4)
print("One-qubit polygon: both overlap formulas verified.")

def dihedral(bits, modulus):
    # Right multiplication by s^bit r on s^a r^b.
    a, b = 0, 0
    for bit in bits:
        a, b = a ^ bit, (1 + (-1)**bit*b) % modulus
    return a, b


for modulus in range(3, 18, 2):
    for length in range(1, 9):
        for bits in product(range(2), repeat=length):
            even = [x for t in bits for x in (t, 1)]
            odd = [bits[0]] + [0]*(modulus-1) + even[2:]
            assert dihedral(even, modulus) == ((length-sum(bits)) % 2, 0)
            assert dihedral(odd, modulus) == ((length-1+sum(bits)) % 2, 0)
    for length in range(1, min(11, modulus), 2):
        assert all(dihedral(w, modulus) != (0, 0) for w in product(range(2), repeat=length))
print("Dihedral examples verified for odd p from 3 to 17 and up to 8 free bits.")

# A nonunitary input example for Theorem 1. Each slot has a trivial input
# and prepares a state diagonal in a known basis. Block one has one slot,
# block two has two slots. Each pair of arrays gives the prior-weighted
# distributions of slot outputs for the two labels in that block.
from math import factorial
joint = [
    (sp.Matrix([3, 1, 0])/7, sp.Matrix([0, 1, 2])/7),
    (sp.Matrix([5, 1, 1, 1])/12, sp.Matrix([0, 1, 2, 1])/12),
]
for a, b in joint:
    assert sum(a+b) == 1 and min(a) >= 0 and min(b) >= 0
d1, d2 = [a-b for a, b in joint]
# Local optimal scores from reading the classical output and taking its sign.
b1, b2 = sum(map(abs, d1)), sum(map(abs, d2))
assert b1 > 0 and b2 > 0
a0, a1 = joint[0]
b0, b_1 = joint[1]
total = kron(a0, b0) + kron(a1, b_1) - kron(a0, b_1) - kron(a1, b0)
assert sum(map(abs, total)) == b1*b2
# The product of |Delta| certificates is diagonal. Its marginal on the
# history is the prefix certificate. Check all edges in history coordinates.
sizes = (3, 2, 2)
outcomes = list(product(*(range(z) for z in sizes)))
def prefix(hist):
    result = {}
    for i, t in enumerate(outcomes):
        key = tuple(t[j] for j in hist)
        local = abs(d1[t[0]]) * abs(d2[2*t[1]+t[2]])
        result[key] = result.get(key, 0) + local
        if len(hist) == 3:
            assert local >= total[i] and local >= -total[i]
    return result
assert prefix(())[()] == b1*b2
for hist in permutations(range(3)):
    for depth in range(3):
        parent, child = prefix(hist[:depth]), prefix(hist[:depth+1])
        for key in parent:
            assert sum(child[key+(u,)] for u in range(sizes[hist[depth]])) == parent[key]
print("Nonunitary labelled blocks: exact product bias", b1*b2, "for all 6 orders.")

# The two-slot example in Section 3.1. For uniform hidden bits, count
# the possible labels at every observed transcript. Each elementary
# outcome (hidden bits and independent erasure flags) is equally likely.
for m, value in [(1, Q(3, 4)), (2, Q(5, 8))]:
    counts = {}
    for data in product((0, 1), repeat=3*m):
        labels = sum(data[:2*m]) % 2
        seen = tuple((data[2*j], None if data[2*m+j] else data[2*j+1])
                     for j in range(m))
        counts.setdefault(seen, [0, 0])[labels] += 1
    assert Q(sum(map(max, counts.values())), 2**(3*m)) == value
print("Erasure example: success 3/4 for one block and 5/8 for two.")

# Proposition 1. Order the two wires of a slot as input, output.
pauli = [eye(2), sp.Matrix([[0, 1], [1, 0]]),
         sp.Matrix([[0, -I], [I, 0]]), sp.diag(1, -1)]
bell = sp.Matrix([1, 0, 0, 1])/sqrt(2)
slots = [kron(eye(2), M.conjugate())*bell for M in pauli]
def trace_output(i, j):
    pair = slots[i]*slots[j].H
    return sp.Matrix(2, 2, lambda r, s:
                     sum(pair[2*r+k, 2*s+k] for k in (0, 1)))

for a, b, c in permutations((1, 2, 3)):
    zero(trace_output(a, b) - pauli[a]*pauli[b]/2)
    zero(trace_output(c, 0) - pauli[c]/2)
    assert trace_output(a, b) in (I*trace_output(c, 0), -I*trace_output(c, 0))
assert (1 + Q(99, 100)**500)/2 < Q(504, 1000)
print("All six Pauli trace identities and the 500-pair bound verified.")

# Equation (10). The random acceptance probability balances the two
# guarantees obtained from independent one-pair tests.
u = sp.Symbol("u", real=True)
t = u*(1-u)
assert sp.cancel((u**2 + t)/(1+t) - u/(1+t)) == 0
print("The two guarantees for the randomized AND rule agree.")

# Theorem 6. Count inversions by the larger index, independently compute
# the phases of the gate action on a basis label and check their residues.
for k in range(2, 7):
    phase_sums = []
    for order in permutations(range(k)):
        exponents = [factorial(j)*sum(i < j for i in order[t+1:])
                     for t, j in enumerate(order)]
        state = [1+i for i in range(k)]
        def phase(path):
            a = state[:]
            exponent = 0
            for i in path:
                exponent += sum(factorial(j)*a[j] for j in range(i+1, k))
                a[i] += 1
            return exponent
        value = phase(order)-phase(range(k))
        assert value == sum(exponents)
        phase_sums.append(value)
    assert sorted(phase_sums) == list(range(factorial(k)))
    for n in {1, 2, max(1, factorial(k)-1), factorial(k)}:
        assert {a % n for a in phase_sums} == set(range(n))
print("Factorial phase construction: all permutations for k = 2 through 6.")
