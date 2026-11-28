from dataclasses import dataclass
from typing import TYPE_CHECKING

from mpmath import mp
import sympy as sy

if TYPE_CHECKING:
  from collections.abc import Callable
  from typing import Any, Literal, Self

  from mpmath import mpf

@dataclass(slots=True, frozen=True)
class Function:
  f: Callable[[mpf], mpf]
  df: Callable[[mpf], mpf]
  d2f: Callable[[mpf], mpf]

  @classmethod
  def from_sympy(cls, symbol: sy.Symbol, symbolic_f: sy.Expr) -> Self:
    symbolic_df = symbolic_f.diff(symbol)
    symbolic_d2f = symbolic_df.diff(symbol)

    return cls(
      f = sy.lambdify(symbol, symbolic_f, modules='mpmath'),
      df = sy.lambdify(symbol, symbolic_df, modules='mpmath'),
      d2f = sy.lambdify(symbol, symbolic_d2f, modules='mpmath'),
    )

@dataclass(slots=True, frozen=True)
class Bound:
  l: mpf
  r: mpf

  def midpoint(self):
    return mp.mpf(0.5) * (self.l + self.r)
