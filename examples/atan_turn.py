import sympy as sy
from mpmath import mp

from remez import Bound, Function, Snapshot, remez
from remez.approximator import OddPolynomial

mp.prec = 256

x = sy.Symbol("x")
target = Function.from_sympy(x, sy.atan(x) / (2 * sy.pi))


iteration = [0]


def callback(snapshot: Snapshot):
	iteration[0] += 1

	print(
		f"[Iteration {iteration[0]}] error={snapshot.error:.9} bound={snapshot.prev_bound:.9}"
	)


result = remez(target, OddPolynomial, Bound(mp.mpf(0), mp.mpf(1)), 7, callback)

print()
print(result.to_c())
