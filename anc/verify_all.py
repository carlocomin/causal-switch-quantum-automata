"""Reproduce the CSQA finite examples and history checks. Run with Python 3."""
if not __debug__:
    raise RuntimeError("Run without -O. These checks rely on assertions.")

from mpmath import iv
import numpy as np
import sympy as sp
from itertools import permutations, product

I2 = np.eye(2, dtype=complex)
X = np.array([[0, 1], [1, 0]], dtype=complex)
Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
Z = np.array([[1, 0], [0, -1]], dtype=complex)
U = (X + Y) / np.sqrt(2)
V_pauli = (-X + Y) / np.sqrt(2)
AXES = [X, Y, Z, U, V_pauli]

plus = np.array([1, 1], dtype=complex) / np.sqrt(2)
minus = np.array([1, -1], dtype=complex) / np.sqrt(2)

C_list = [(I2, I2)]
for S in AXES:
    C_list += [(I2, S), (S, I2), (S, S)]
K_list = [(S1, S2) for i, S1 in enumerate(AXES) for j, S2 in enumerate(AXES)
          if i != j and np.allclose(S1 @ S2, -S2 @ S1)]


def switch_op(U_op, V_op):
    return (np.kron(np.array([[1, 0], [0, 0]]), V_op @ U_op)
            + np.kron(np.array([[0, 0], [0, 1]]), U_op @ V_op))


def ptrace(M, dims, keep):
    n = len(dims)
    T = M.reshape(*dims, *dims)
    drop = [i for i in range(n) if i not in keep]
    for idx in sorted(drop, reverse=True):
        cur_n = T.ndim // 2
        T = np.trace(T, axis1=idx, axis2=idx + cur_n)
    d_keep = int(np.prod([dims[i] for i in keep]))
    return T.reshape(d_keep, d_keep)


def choi(G):
    phi = np.array([1, 0, 0, 1], dtype=complex)
    v = np.kron(I2, G) @ phi
    return np.outer(v, v.conj())


def ket(*bits):
    v = np.zeros(1 << len(bits), dtype=complex)
    idx = sum(b << (len(bits) - 1 - k) for k, b in enumerate(bits))
    v[idx] = 1.0
    return v


# =====================================================================
# 1. THEOREMS 2 & 3: CPTP-CSQA (OR, MOD_3) AND UNITARY CSQA (S_3)
# =====================================================================
def check_reset_and_reversible_examples():
    print("=" * 72)
    print("1. THEOREMS 2 & 3: CPTP-CSQA (OR, MOD_3) & UNITARY CSQA (S_3)")
    print("=" * 72)
    rng = np.random.default_rng(12345)

    def test_cptp_dfa(name, n_states, delta, accept_states, n_trials=200):
        kraus = []
        for q in range(n_states):
            ket_q = np.zeros(n_states, dtype=complex); ket_q[q] = 1.0
            for b, bra_g in [(0, plus), (1, minus)]:
                q_next = delta(q, b)
                ket_qn = np.zeros(n_states, dtype=complex); ket_qn[q_next] = 1.0
                K_GPA = np.einsum("gh,pq,ab->gpahqb",
                                  np.outer(plus, bra_g.conj()), I2,
                                  np.outer(ket_qn, ket_q.conj())).reshape(4*n_states, 4*n_states)
                kraus.append(K_GPA)
        cptp_err = np.linalg.norm(sum(K.conj().T @ K for K in kraus) - np.eye(4 * n_states))
        assert cptp_err < 1e-13
        max_err = 0.0
        for _ in range(n_trials):
            bits = rng.integers(0, 2, size=int(rng.integers(1, 16)))
            psi_P = rng.normal(size=2) + 1j * rng.normal(size=2); psi_P /= np.linalg.norm(psi_P)
            q0 = np.zeros(n_states, dtype=complex); q0[0] = 1.0
            psi0 = np.kron(np.kron(plus, psi_P), q0)
            rho = np.outer(psi0, psi0.conj())
            q_true = 0
            for b in bits:
                U_op, V_op = (K_list if b else C_list)[int(rng.integers(0, len(K_list if b else C_list)))]
                ph1, ph2 = np.exp(1j * rng.uniform(0, 2*np.pi, size=2))
                S_GPA = np.kron(switch_op(ph1 * U_op, ph2 * V_op), np.eye(n_states))
                rho = S_GPA @ rho @ S_GPA.conj().T
                rho = sum(K @ rho @ K.conj().T for K in kraus)
                q_true = delta(q_true, int(b))
            rho_A = ptrace(rho, [2, 2, n_states], [2])
            p_acc = sum(rho_A[q, q].real for q in accept_states)
            max_err = max(max_err, abs(p_acc - (1.0 if q_true in accept_states else 0.0)))
        assert max_err < 1e-12
        print(f"  Theorem 2 ({name:5s}): CPTP defect = {cptp_err:.2e}, max err ({n_trials} words) = {max_err:.2e}")

    test_cptp_dfa("OR", 2, lambda q, b: 1 if (q == 1 or b == 1) else 0, {1})
    test_cptp_dfa("MOD_3", 3, lambda q, b: (q + b) % 3, {0})

    # S_3 unitary CSQA
    def comp(p, q): return tuple(p[q[i]] for i in range(3))
    S3 = list(permutations([0, 1, 2]))
    idx_of = {g: i for i, g in enumerate(S3)}
    g0, g1, g0_inv = (1, 2, 0), (0, 2, 1), (2, 0, 1)
    h = comp(g1, g0_inv)
    assert comp(h, h) == (0, 1, 2)

    def rho_R(g):
        M = np.zeros((6, 6), dtype=complex)
        for x in S3:
            M[idx_of[comp(x, g)], idx_of[x]] = 1.0
        return M

    coset_reps, seen = [], set()
    for x in S3:
        if x not in seen:
            coset_reps.append(x); seen.add(x); seen.add(comp(x, h))
    V_map = np.zeros((6, 6), dtype=complex)
    for j, t in enumerate(coset_reps):
        th = comp(t, h)
        V_map[j, idx_of[t]] = V_map[j, idx_of[th]] = 1 / np.sqrt(2)
        V_map[3 + j, idx_of[t]] = 1 / np.sqrt(2)
        V_map[3 + j, idx_of[th]] = -1 / np.sqrt(2)
    W_S3 = V_map @ rho_R(g0) @ V_map.conj().T
    assert np.allclose(V_map @ rho_R(h) @ V_map.conj().T, np.kron(Z, np.eye(3)))
    phi0_S3 = V_map[:, idx_of[(0, 1, 2)]]
    W_S3_t = W_S3.reshape(2, 3, 2, 3)

    max_s3_err = 0.0
    for _ in range(300):
        bits = rng.integers(0, 2, size=int(rng.integers(1, 21)))
        psi_P = rng.normal(size=2) + 1j * rng.normal(size=2); psi_P /= np.linalg.norm(psi_P)
        state = np.einsum("ga,p->gpa", phi0_S3.reshape(2, 3), psi_P)
        cur_g = (0, 1, 2)
        for b in bits:
            U_op, V_op = (K_list if b else C_list)[int(rng.integers(0, len(K_list if b else C_list)))]
            ph1, ph2 = np.exp(1j * rng.uniform(0, 2*np.pi, size=2))
            S_uv = switch_op(ph1 * U_op, ph2 * V_op).reshape(2, 2, 2, 2)
            state = np.einsum("gphq,hqa->gpa", S_uv, state)
            state = np.einsum("gahb,hpb->gpa", W_S3_t, state)
            cur_g = comp(cur_g, g1 if b else g0)
        target_GA = V_map[:, idx_of[cur_g]]
        rho_GA = np.einsum("gpa,hpb->gahb", state, state.conj()).reshape(6, 6)
        max_s3_err = max(max_s3_err, abs(1.0 - np.real(target_GA.conj() @ rho_GA @ target_GA)))
    assert max_s3_err < 1e-12
    print(f"  Theorem 3 (S_3 unitary CSQA): max err (300 words) = {max_s3_err:.2e}")


def check_full_probe_counterexample():
    shift = np.roll(np.eye(3), 1, axis=0)
    active = (np.kron(X, np.eye(3)), np.kron(Z, shift))
    assert np.allclose(active[0] @ active[1], -active[1] @ active[0])
    switches = (switch_op(np.eye(6), np.eye(6)), switch_op(*active))
    for labels in product(range(2), repeat=6):
        state = np.eye(12)[:, 0]
        for label in labels:
            state = switches[label] @ state
        distribution = np.sum(abs(state.reshape(2, 2, 3))**2, axis=(0, 1))
        assert np.allclose(distribution, np.eye(3)[sum(labels) % 3])
    print("  Full-probe MOD_3 counterexample: exact qutrit residue on all 64 length-six words")


# =====================================================================
# 2. THEOREM 4: UNBALANCED 3D IRREP OF A_5 -> dim(Q) = 2
# =====================================================================
def check_representation():
    print("\n" + "=" * 72)
    print("2. THEOREM 4: UNBALANCED 3D IRREP OF A_5 EMBEDDED INTO dim(Q) = 2")
    print("=" * 72)
    c72 = np.cos(2 * np.pi / 5)
    cos_a = np.sqrt(1.0 / (2.0 * (1.0 - c72)))
    sin_a = np.sqrt(1.0 - cos_a**2)
    u = np.array([sin_a, 0.0, cos_a])
    H_3d = 2 * np.outer(u, u) - np.eye(3)
    G0_3d = np.array([[c72, -np.sin(2*np.pi/5), 0],
                      [np.sin(2*np.pi/5), c72, 0],
                      [0, 0, 1.0]])
    G1_3d = H_3d @ G0_3d
    assert np.allclose(H_3d @ H_3d, np.eye(3))
    assert np.allclose(np.linalg.matrix_power(G0_3d, 5), np.eye(3))
    assert np.allclose(np.linalg.matrix_power(G1_3d, 3), np.eye(3))

    v1 = np.array([0.0, 1.0, 0.0])
    v2 = np.array([cos_a, 0.0, -sin_a])
    Q = np.zeros((4, 4), dtype=complex)
    Q[:3, 0] = u; Q[3, 1] = 1.0; Q[:3, 2] = v1; Q[:3, 3] = v2
    Psi_g0_4d = np.eye(4, dtype=complex); Psi_g0_4d[:3, :3] = G0_3d.T
    Psi_h_4d = np.eye(4, dtype=complex); Psi_h_4d[:3, :3] = H_3d.T
    W_A5 = Q.conj().T @ Psi_g0_4d @ Q
    Z_chk = Q.conj().T @ Psi_h_4d @ Q
    assert np.allclose(Z_chk, np.kron(Z, I2))

    rng = np.random.default_rng(2026)
    max_err = 0.0
    for _ in range(500):
        bits = rng.integers(0, 2, size=20)
        M_tot = np.eye(4, dtype=complex)
        G_tot = np.eye(3, dtype=complex)
        for b in bits:
            M_tot = ((W_A5 @ Z_chk) if b else W_A5) @ M_tot
            G_tot = G_tot @ (G1_3d if b else G0_3d)
        rec = Q @ M_tot @ Q.conj().T
        max_err = max(max_err, np.linalg.norm(rec[:3, :3] - G_tot.T), abs(rec[3, 3] - 1.0))
    assert max_err < 1e-12
    print(f"  500 random words in A_5: max representation/leakage err = {max_err:.2e}")


# =====================================================================
# 3. SECTION 6.1: ABELIAN Z_p x Z_2 PRODUCT-TRANSITION CSQA (p = 29)
# =====================================================================
def check_abelian_product_csqa():
    print("\n" + "=" * 72)
    print("3. SECTION 6.1: ABELIAN Z_p x Z_2 PRODUCT-TRANSITION CSQA (p = 29)")
    print("=" * 72)
    p = 29
    rng = np.random.default_rng(31415)
    # 12 random frequencies k in {1..p-1} on A = C^12, W = I_G x diag(e^{i 2pi k/p})
    d_A = 12
    ks = rng.integers(1, p, size=d_A)
    W_A = np.diag(np.exp(2j * np.pi * ks / p))
    phi_A = np.ones(d_A, dtype=complex) / np.sqrt(d_A)

    max_yes_err = 0.0
    max_no_acc = 0.0
    for trial in range(200):
        L = int(rng.integers(1, 35))
        bits = list(rng.integers(0, 2, size=L))
        if trial % 2 == 0:
            # Force |w| == 0 mod p and even parity
            pad_len = (p - (len(bits) % p)) % p
            if pad_len == 0 and (sum(bits) % 2 == 1):
                pad_len = p
            bits += [0] * pad_len
            if sum(bits) % 2 == 1:
                bits[-1] ^= 1
        in_lang = (len(bits) % p == 0) and (sum(bits) % 2 == 0)

        psi_P = rng.normal(size=2) + 1j * rng.normal(size=2); psi_P /= np.linalg.norm(psi_P)
        st = np.einsum("g,p,a->gpa", plus, psi_P, phi_A)
        for b in bits:
            U_op, V_op = (K_list if b else C_list)[int(rng.integers(0, len(K_list if b else C_list)))]
            ph1, ph2 = np.exp(1j * rng.uniform(0, 2*np.pi, size=2))
            S_uv = switch_op(ph1 * U_op, ph2 * V_op).reshape(2, 2, 2, 2)
            st = np.einsum("gphq,hqa->gpa", S_uv, st)
            st = np.einsum("ab,gpb->gpa", W_A, st)
        v_p = np.einsum("g,a,gpa->p", plus.conj(), phi_A.conj(), st)
        p_acc = float(np.real(np.vdot(v_p, v_p)))
        if in_lang:
            max_yes_err = max(max_yes_err, abs(1.0 - p_acc))
        else:
            max_no_acc = max(max_no_acc, p_acc)

    assert max_yes_err < 1e-12 and max_no_acc < 0.35
    print(f"  p=29, dim(Q)={d_A}, W = I_G x W_Q (200 words):")
    print(f"    YES max |1 - P_acc| = {max_yes_err:.2e},  NO max P_acc = {max_no_acc:.4f}")


# =====================================================================
# 4. LEMMA 3: PRODUCT-TRANSITION IMPOSSIBILITY ON D_{2p} (CIRCLE PACKING)
# =====================================================================
def check_dihedral_packing():
    print("\n" + "=" * 72)
    print("4. LEMMA 3: PRODUCT-TRANSITION IMPOSSIBILITY ON D_{2p} (CIRCLE PACKING)")
    print("=" * 72)
    def mul_D2p(e1, e2, p):
        a1, b1 = e1; a2, b2 = e2
        return (a1 ^ a2, (((-1)**a2) * b1 + b2) % p)

    for p in [5, 7, 11, 13]:
        g0, g1 = (0, 1), (1, 1)
        words = []
        for k in range(p):
            w = [0]*k + [1] + [0]*(p - 1 - k) + [1] + [0]*(p - 1)
            assert len(w) == 2 * p
            cur = (0, 0)
            for b in w: cur = mul_D2p(cur, g1 if b else g0, p)
            assert cur == (0, (2 * k) % p)
            words.append(cur)
        for k in range(p):
            for j in range(p):
                prod_el = mul_D2p(words[k], words[(p - j) % p], p)
                assert (prod_el == (0, 0)) == (k == j)

    rng = np.random.default_rng(99)
    for _ in range(50):
        phases = rng.uniform(-np.pi, np.pi, size=2)
        rotation = np.diag(np.exp(1j * phases))
        basis, _ = np.linalg.qr(rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2)))
        other = rotation @ basis @ Z @ basis.conj().T
        p = 13
        power = np.linalg.matrix_power
        common = power(rotation, p - 1) @ other @ power(rotation, p - 1)
        actions = []
        for k in range(p):
            action = power(rotation, p-1) @ other @ power(rotation, p-1-k) @ other @ power(rotation, k)
            assert np.allclose(action, common @ power(rotation, -k) @ other @ power(rotation, k))
            actions.append(action)
        circle = np.exp(1j * np.arange(p) * (phases[1] - phases[0]))
        for k in range(1, p):
            distance = np.linalg.norm(actions[k] - actions[0], ord=2)
            assert np.isclose(distance, abs(other[0, 1]) * abs(circle[k] - circle[0]))
    bound = np.pi / np.arcsin(1/3)
    assert 9 < bound < 11
    print(f"  Equal-length suffix witnesses and circle identity verified; delta=1/3 gives p <= {bound:.6f}")


def check_dihedral_fingerprint():
    print("\n5. THEOREM 5: DIHEDRAL FINGERPRINT")
    p = 4999
    frequencies = [4252, 3184, 2555, 1348, 1538, 204, 376, 82, 876, 4065, 3246,
                   4562, 2517, 3032, 4852, 3646, 3160, 2717, 2799, 4674, 1386, 4078]
    t = len(frequencies)
    iv.dps = 25
    angles = [2 * iv.pi * k / p for k in range(p)]
    real_parts = [iv.cos(angle) for angle in angles]
    imag_parts = [iv.sin(angle) for angle in angles]
    threshold = iv.mpf("0.331993")
    # Negative residues conjugate the overlap and have the same acceptance.
    for j in range(1, (p + 1) // 2):
        indices = [(j * k) % p for k in frequencies]
        real = sum(real_parts[i] for i in indices) / t
        imag = sum(imag_parts[i] for i in indices) / t
        assert (real**2 + imag**2).b < threshold.a
    print(f"  p={p}, dim(Q)={t}: interval upper bound < 0.331993 for every nonzero rotation")

    # Apply the actual oracle switch to G,P, then W to G,A. Track the expected
    # right product in normal form s^b r^j independently of the amplitudes.
    hadamard = np.column_stack((plus, minus))
    change = np.kron(hadamard, np.eye(t))
    phases = np.exp(2j * np.pi * np.array(frequencies) / p)
    transition = change @ np.diag(np.r_[phases.conj(), phases]) @ change.conj().T
    transition = transition.reshape(2, t, 2, t)
    initial = np.outer(plus, np.ones(t) / np.sqrt(t))
    probe = np.array([1., 1j]) / np.sqrt(2)
    rng = np.random.default_rng(19)
    for length in range(8):
        for labels in product(range(2), repeat=length):
            state = np.einsum("ga,p->gpa", initial, probe)
            reflection, exponent = 0, 0
            for label in labels:
                blocks = K_list if label else C_list
                first, second = blocks[rng.integers(len(blocks))]
                switch = switch_op(first, second).reshape(2, 2, 2, 2)
                state = np.einsum("gphq,hqa->gpa", switch, state)
                state = np.einsum("gahb,hpb->gpa", transition, state)
                exponent = (1 + (-1)**label * exponent) % p
                reflection ^= label
            accepted_probe = np.einsum("ga,gpa->p", initial.conj(), state)
            probability = np.vdot(accepted_probe, accepted_probe).real
            expected = 0 if reflection else abs(np.mean(phases**exponent))**2
            assert np.isclose(probability, expected, atol=1e-10, rtol=0)
    print("  Oracle-to-readout check: all 255 label words through length seven")


# =====================================================================
# 6. THEOREM 1: TWO-BLOCK HISTORY CHECK (64 EDGES + 24 LEAVES)
# =====================================================================
def check_history_products():
    print("\n" + "=" * 72)
    print("6. THEOREM 1: TWO-BLOCK HISTORY CHECK (64 EDGES + 24 LEAVES)")
    print("=" * 72)
    phi0, phiz = (ket(0, 0) + ket(1, 1)) / np.sqrt(2), (ket(0, 0) - ket(1, 1)) / np.sqrt(2)
    P0, Pz = np.outer(phi0, phi0.conj()), np.outer(phiz, phiz.conj())
    k00, k01, k10, k11 = [np.outer(ket(*b), ket(*b)) for b in [(0,0),(0,1),(1,0),(1,1)]]
    planar = [X, Y, U, V_pauli]
    W0 = (0.25 * sum(np.kron(choi(I2), choi(S)).T + np.kron(choi(S), choi(I2)).T for S in planar) / 8
          + 0.25 * sum(np.kron(choi(S), choi(S)).T for S in planar) / 4)
    W1 = (0.25 * sum(np.kron(choi(Z), choi(S)).T + np.kron(choi(S), choi(Z)).T for S in planar) / 8
          + 0.25 * (np.kron(choi(X), choi(Y)).T + np.kron(choi(Y), choi(X)).T
                    + np.kron(choi(U), choi(V_pauli)).T + np.kron(choi(V_pauli), choi(U)).T) / 4)
    Gamma = (0.25 * np.kron(P0 + Pz, k01 + k10)
             + 0.25 * (np.kron(k01, k01) + np.kron(k10, k10))
             + 0.50 * (np.kron(k01, k10) + np.kron(k10, k01))
             + (np.sqrt(2) / 8) * (np.kron(k01, k11) + np.kron(k10, k00))
             + ((2 + np.sqrt(2)) / 8) * (np.kron(k01, k00) + np.kron(k10, k11)))
    perm = np.zeros((16, 16))
    for idx in range(16):
        ai, ao, bi, bo = (idx >> 3) & 1, (idx >> 2) & 1, (idx >> 1) & 1, idx & 1
        perm[(bi << 3) | (bo << 2) | (ai << 1) | ao, idx] = 1.0
    beta_star = (2 + np.sqrt(2)) / 4
    Delta_T = W0 - W1
    Y_ab = 2 * Gamma - (W0 + W1)
    Y_ba = perm @ Y_ab @ perm.T
    print("  Symmetric six-gate example:")
    verify_prefix_tree(Y_ab, Y_ba, Delta_T, beta_star)

    # Mix the original prior with a single commuting block (I,X). This gives
    # unequal class weights and different first-slot marginals. Use feasible
    # unequal-root certificates to exercise padding, without assuming optimality.
    alpha = 0.2
    extra = 0.01
    atom = np.kron(choi(I2), choi(X)).T
    mean = (1 - alpha) * (W0 + W1) + alpha * atom
    difference = (1 - alpha) * Delta_T + alpha * atom
    root = (1 - alpha) * (1 + beta_star) / 2 + alpha
    gamma_ab = (1 - alpha) * Gamma + alpha * atom
    gamma_ba = (1 - alpha) * (perm @ Gamma @ perm.T) + alpha * atom + extra * mean
    padded_ab = gamma_ab + extra * mean
    print("  Asymmetric, class-imbalanced prior with padded order-specific bounds:")
    verify_prefix_tree(2 * padded_ab - mean, 2 * gamma_ba - mean, difference, 2 * (root + extra) - 1)


def verify_prefix_tree(Y_ab, Y_ba, Delta_T, beta_star):
    # The leaves use canonical [A,B] wire order in both cases.
    first_A = ptrace(Y_ab, [2, 2, 2, 2], [0, 1]) / 2
    first_B = ptrace(Y_ba, [2, 2, 2, 2], [2, 3]) / 2

    def build_Z(sigma):
        n_slots = len(sigma)
        if n_slots == 0:
            return np.array([[beta_star**2]], dtype=complex)
        pos = {s: idx for idx, s in enumerate(sigma)}
        factors, u = [], 0
        for blk_a, blk_b in [(0, 1), (2, 3)]:
            in_a, in_b = blk_a in pos, blk_b in pos
            if in_a and in_b:
                factors.append(([pos[blk_a], pos[blk_b]], Y_ab if pos[blk_a] < pos[blk_b] else Y_ba))
            elif in_a: factors.append(([pos[blk_a]], first_A))
            elif in_b: factors.append(([pos[blk_b]], first_B))
            else: u += 1
        order_slots = []
        M = np.array([[beta_star**u]], dtype=complex)
        for slist, mat in factors:
            M = np.kron(M, mat); order_slots.extend(slist)
        inv_perm = [order_slots.index(i) for i in range(n_slots)]
        T = M.reshape([4]*n_slots + [4]*n_slots)
        return np.transpose(T, inv_perm + [n_slots + p for p in inv_perm]).reshape(4**n_slots, 4**n_slots)

    max_err, edges = 0.0, 0
    for length in range(4):
        for sigma in permutations(range(4), length):
            Z_sig = build_Z(sigma)
            for k in range(4):
                if k in sigma: continue
                tr_ko = ptrace(build_Z(sigma + (k,)), [4]*length + [2, 2], list(range(length + 1)))
                max_err = max(max_err, np.linalg.norm(tr_ko - np.kron(Z_sig, I2)))
                edges += 1
    Delta2_canon = np.kron(Delta_T, Delta_T)
    min_eig = float("inf")
    for pi in permutations(range(4)):
        Z_pi = build_Z(pi)
        Delta2_pi = np.transpose(Delta2_canon.reshape([4]*8), list(pi) + [4 + p for p in pi]).reshape(256, 256)
        min_eig = min(min_eig, np.linalg.eigvalsh(Z_pi - Delta2_pi).min(), np.linalg.eigvalsh(Z_pi + Delta2_pi).min())
    assert edges == 64 and max_err < 1e-14 and min_eig > -1e-14
    print(f"  64 prefix edges checked: max residual = {max_err:.2e}")
    print(f"  24 leaves checked:       min eigval   = {min_eig:.2e}")


# =====================================================================
# 7. THEOREM 7: NON-SCALAR K = i*Z STREAMING PARITY CSQA
# =====================================================================
def check_unknown_probe():
    print("\n" + "=" * 72)
    print("7. THEOREM 7: NON-SCALAR K = i*Z STREAMING PARITY CSQA")
    print("=" * 72)
    def Rz(theta): return np.diag([np.exp(-1j * theta / 2), np.exp(1j * theta / 2)])
    K_op = 1j * Z
    W_K = np.kron(np.array([[1, 0], [0, 0]]), K_op.conj().T) + np.kron(np.array([[0, 0], [0, 1]]), I2)
    rng = np.random.default_rng(777)
    max_err = 0.0
    for _ in range(300):
        bits = rng.integers(0, 2, size=int(rng.integers(1, 21)))
        psi_P = rng.normal(size=2) + 1j * rng.normal(size=2); psi_P /= np.linalg.norm(psi_P)
        state = np.kron(plus, psi_P)
        for b in bits:
            R = Rz(rng.uniform(0, 2 * np.pi))
            U_op = R @ (Rz(-np.pi / 2) if b else Rz(np.pi / 2)) @ R.conj().T
            V_op = R @ X @ R.conj().T
            ph1, ph2 = np.exp(1j * rng.uniform(0, 2*np.pi, size=2))
            state = W_K @ switch_op(ph1 * U_op, ph2 * V_op) @ state
        rho_G = ptrace(np.outer(state, state.conj()), [2, 2], [0])
        target_G = minus if (sum(bits) % 2 == 1) else plus
        max_err = max(max_err, abs(1.0 - np.real(target_G.conj() @ rho_G @ target_G)))
    assert max_err < 1e-12
    print(f"  300 random words (K = i*Z): max err = {max_err:.2e}")


if __name__ == "__main__":
    import platform
    print(f"python {platform.python_version()}, numpy {np.__version__}, sympy {sp.__version__}")
    check_reset_and_reversible_examples()
    check_full_probe_counterexample()
    check_representation()
    check_abelian_product_csqa()
    check_dihedral_packing()
    check_dihedral_fingerprint()
    check_history_products()
    for flip_rate in (0, 0.073, 0.13, 0.131, 0.5):
        correct = 1.0
        for length in range(1, 21):
            correct = (1-flip_rate)*correct + flip_rate*(1-correct)
            assert np.isclose(correct, (1+(1-2*flip_rate)**length)/2)
    print("  Corollary 2: phase-flip recurrence verified through length 20")
    check_unknown_probe()
    print("\nALL 7 VERIFICATION MODULES PASSED.")
