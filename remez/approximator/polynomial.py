from dataclasses import dataclass
from typing import TYPE_CHECKING, cast, override

from mpmath import mp, mpf

from .base import Approximator

if TYPE_CHECKING:
  from typing import Self
  from ..utils import Function, Bound


@dataclass(slots=True, frozen=True)
class Polynomial(Approximator):
  coeffs: list[mpf]

  @classmethod
  @override
  def initialize_points(cls, n_terms: int, bound: Bound) -> list[mpf]:
    mid, half = bound.midpoint(), (bound.r - bound.l) * 0.5
    return [mid - half * mp.cos((2 * k + 1) * mp.pi / (2 * n_terms)) for k in range(n_terms)]

  @classmethod
  @override
  def interpolate(cls, target: Function, n_terms: int, bound: Bound) -> tuple[Self, list]:
    points = cls.initialize_points(n_terms, bound)
    lhs = mp.matrix(n_terms, n_terms)
    rhs = mp.matrix(n_terms, 1)

    for i, point in enumerate(points):
      b = mp.mpf(1)
      for j in range(n_terms):
        lhs[i, j] = b
        b *= point
      rhs[i] = target.f(point)

    coeffs, _ = mp.qr_solve(lhs, rhs)
    return cls(coeffs=coeffs[::-1]), points

  @classmethod
  @override
  def minimax_fit(cls, target: Function, points: list[mpf]) -> tuple[Self, mpf]:
    n = len(points)
    lhs = mp.matrix(n, n)
    rhs = mp.matrix(n, 1)
    sgn = 1

    for i, point in enumerate(points):
      b = mp.mpf(1)
      for j in range(n - 1):
        lhs[i, j] = b
        b *= point
      lhs[i, n - 1] = sgn
      sgn *= -1
      rhs[i] = target.f(point)

    res, _ = mp.qr_solve(lhs, rhs)
    *coeffs, err = res
    return cls(coeffs=coeffs[::-1]), err

  @override
  def evaluate(self, x: mpf) -> mpf:
    y = mp.mpf(0)
    for coeff in self.coeffs:
      y = y * x + coeff
    return y

  @override
  def evaluate_with_derivative(self, x) -> tuple[mpf, mpf]:
    y = mp.mpf(0)
    dy = mp.mpf(0)
    for coeff in self.coeffs:
      dy = dy * x + y
      y = y * x + coeff
    return y, dy

  @override
  def differentiate(self) -> Polynomial:
    n = len(self.coeffs)
    return Polynomial(coeffs=[(n - 1 - i) * coeff for i, coeff in enumerate(self.coeffs[:-1])])

  @override
  def to_c(self) -> str:
    if len(self.coeffs) == 0:
      return "double f(double x) {\n  return 0.0;\n}"
    if len(self.coeffs) == 1:
      return f"double f(double x) {{\n  return {self.coeffs[0]};\n}}"

    lines = [
      "double f(double x) {",
      f"  double y = {self.coeffs[0]};",
    ]

    for coeff in self.coeffs[1:]:
      lines.append(f"  y = y * x + {coeff};")

    lines.append("  return y;")
    lines.append("}")
    return "\n".join(lines)
