import sympy as sy
from mpmath import mp

from remez import Bound, Function, Snapshot, remez
from remez.approximator import Polynomial

mp.prec = 256

x = sy.Symbol("x")
f = mp.mpf("1.055") * x ** (1 / mp.mpf("2.4")) - mp.mpf("0.055")
target = Function.from_sympy(x, f)


iteration = [0]


def callback(snapshot: Snapshot):
	iteration[0] += 1

	print(
		f"[Iteration {iteration[0]}] error={snapshot.error:.9} bound={snapshot.prev_bound:.9}"
	)


result = remez(target, Polynomial, Bound(mp.mpf("0.0031308"), mp.mpf(1)), 11, callback)

print()
print(result.to_c())
