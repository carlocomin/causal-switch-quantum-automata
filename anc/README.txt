Causal-Switch Quantum Automata and an Exact Parity Law
Carlo Comin
Computational checks

Place all the ancillary files in one directory. From that directory,
use Python 3 with assertions enabled and run

    python -m pip install -r requirements.txt
    python exact_checks.py
    python check_certificates.py
    python verify_all.py

The reference runs use Python 3.12.14, NumPy 2.3.5, SymPy 1.14.0
and mpmath 1.3.0. See expected_output_<program>.txt for each run.
The last digits of floating point diagnostics can vary by platform.

exact_checks.py verifies the single-qubit polygon scores, the dihedral
encodings, two examples with nonunitary channels, the Pauli trace
identities in Proposition 1, the bound at 500 pairs, the randomized
AND calculation and the permutation phase construction through six gates.

check_certificates.py checks the equal-length words, the full-access
probe examples, and all 4,998 rotation scores at p = 4999. Integer
Taylor bounds certify the comparison with 0.331993.

verify_all.py simulates the automata, tests the compression examples,
and checks the trace identities of the two-pair history tree for two
priors. One has unequal label probabilities and no swap symmetry.
It also tests the phase-flip recurrence and unknown-probe example.

The six gates used for numerical history checks are specified directly
in the script. No solver or external data is required. The finite tests
supplement the proofs.
