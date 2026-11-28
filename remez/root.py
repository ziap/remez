from typing import TYPE_CHECKING, cast

from mpmath import mp

from .utils import Bound


if TYPE_CHECKING:
  from mpmath import mpf

  from collections.abc import Callable

  from .approximator.base import Approximator


type DualFunction = Callable[[mpf], tuple[mpf, mpf]]


def solve_root(f: DualFunction, bound: Bound, fallback):
  tol = mp.eps * 1024
  steps = 2 * cast(int, mp.prec)

  fl, _ = f(bound.l)
  fr, _ = f(bound.r)

  x = bound.midpoint()

  while steps > 0:
    ex, de = f(x)
    if abs(ex) < tol:
      break

    next_x = x - ex / de
    if next_x >= bound.l and next_x <= bound.r:
      x = next_x
      steps -= 1
    else:
      if fl * fr >= 0:
        return fallback

      m = bound.midpoint()
      fm, _ = f(m)
      if fl * fm < 0:
        fr = fm
        bound = Bound(bound.l, m)
      else:
        fl = fm
        bound = Bound(m, bound.r)

      x = bound.midpoint()
      steps -= 1
  else:
    err, _ = f(x)
    print(f"WARNING: root finding failed to converge with error: {err}")

  return x
