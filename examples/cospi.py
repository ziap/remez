import sympy as sy
from mpmath import mp

from remez import Bound, Function, Snapshot, remez
from remez.approximator import EvenPolynomial

mp.prec = 256

x = sy.Symbol("x")
target = Function.from_sympy(x, sy.cos(sy.pi * x))


iteration = [0]


def callback(snapshot: Snapshot):
	iteration[0] += 1

	print(
		f"[Iteration {iteration[0]}] error={snapshot.error:.9} bound={snapshot.prev_bound:.9}"
	)


result = remez(target, EvenPolynomial, Bound(mp.mpf(0), mp.mpf(1)), 7, callback)

print()
print(result.to_c())
