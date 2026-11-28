import mpmath as mp
from dataclasses import dataclass
from typing import TYPE_CHECKING

from .root import solve_root
from .utils import Function, Bound


if TYPE_CHECKING:
  from collections.abc import Callable
  from mpmath import mpf
  from approximator.base import Approximator
  from typing import Self


@dataclass(slots=True, frozen=True)
class Config:
  cls: type[Approximator]
  target: Function
  bound: Bound


@dataclass(slots=True, frozen=True)
class Snapshot:
  config: Config
  points: list[mpf]
  approximator: Approximator
  error: mpf
  prev_bound: mpf

  @classmethod
  def with_roots(cls, config: Config, poly: Approximator, roots: list):
    extremas = []

    fn = poly.error_derivative(config.target)

    extremas.append(solve_root(
      f=fn,
      bound=Bound(config.bound.l, roots[0]),
      fallback=config.bound.l,
    ))

    for i in range(1, len(roots)):
      extrema = solve_root(
        f=fn,
        bound=Bound(roots[i - 1], roots[i]),
        fallback=None,
      )
      assert extrema is not None
      extremas.append(extrema)

    extremas.append(solve_root(
      f=fn,
      bound=Bound(roots[len(roots) - 1], config.bound.r),
      fallback=config.bound.r
    ))

    extrema_errors = list(abs(config.target.f(x) - poly.evaluate(x)) for x in extremas)
    max_error = max(extrema_errors)
    bound = (max_error - min(extrema_errors))

    approximator, err = config.cls.minimax_fit(config.target, extremas)

    return cls(
      config=config,
      points=extremas,
      approximator=approximator,
      error=err,
      prev_bound=bound,
    )

  @classmethod
  def init(cls, target: Function, approximator_cls: type[Approximator], bound: Bound, n_terms: int):
    config = Config(cls=approximator_cls, target=target, bound=bound)
    approximator, roots = config.cls.interpolate(config.target, n_terms, bound)
    return cls.with_roots(config=config, poly=approximator, roots=roots)

  def step(self) -> Self:
    fn = self.approximator.error(self.config.target)
    roots = [
      solve_root(
        f=fn,
        bound=Bound(self.points[i - 1], self.points[i]),
        fallback=(self.points[i - 1] + self.points[i]) * 0.5,
      ) for i in range(1, len(self.points))
    ]

    return self.with_roots(
      config=self.config,
      poly=self.approximator,
      roots=roots,
    )


def noop(_: Snapshot):
  pass


def remez(
  target: Function,
  approximator_cls: type[Approximator],
  bound: Bound,
  n_terms: int,
  callback: Callable[[Snapshot], None] = noop,
) -> Approximator:
  tol = mp.eps * 1024
  approx = Snapshot.init(target, approximator_cls, bound, n_terms)
  callback(approx)

  iteration = 20
  while iteration > 0 and approx.prev_bound >= tol:
    approx = approx.step()
    iteration -= 1
    callback(approx)

  if approx.prev_bound >= tol:
    print(f"WARNING: remez failed to converge with remaining bound: {approx.prev_bound}")

  return approx.approximator
