from dataclasses import dataclass
from typing import TYPE_CHECKING, cast, override

from mpmath import mp, mpf

from .base import Approximator

if TYPE_CHECKING:
  from typing import Self
  from ..utils import Function, Bound


def _validate_bound(bound: Bound) -> tuple[mpf, mpf, bool]:
  if bound.l >= bound.r:
    raise ValueError(f"Invalid bound: {bound}")
  if bound.l < 0 < bound.r:
    raise ValueError(f"Even/Odd polynomials require a domain not containing 0 in its interior: {bound}")
  if bound.r <= 0:
    return -bound.r, -bound.l, True
  return bound.l, bound.r, False


@dataclass(slots=True, frozen=True)
class OddPolynomial(Approximator):
  coeffs: list[mpf]

  @classmethod
  @override
  def initialize_points(cls, n_terms: int, bound: Bound) -> list[mpf]:
    a, b, flipped = _validate_bound(bound)
    if a == 0:
      points = [
        b * mp.sin((k + 1) * mp.pi / (2 * n_terms + 1))
        for k in range(n_terms)
      ]
    else:
      points = []
      for k in range(n_terms):
        phi = (k + 0.5) * mp.pi / (2 * n_terms)
        points.append(mp.hypot(a * mp.cos(phi), b * mp.sin(phi)))
    return [-x for x in reversed(points)] if flipped else points

  @classmethod
  @override
  def interpolate(cls, target: Function, n_terms: int, bound: Bound) -> tuple[Self, list[mpf]]:
    points = cls.initialize_points(n_terms, bound)
    lhs = mp.matrix(n_terms, n_terms)
    rhs = mp.matrix(n_terms, 1)

    for i, point in enumerate(points):
      b = point
      p2 = point * point
      for j in range(n_terms):
        lhs[i, j] = b
        b *= p2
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
      b = point
      p2 = point * point
      for j in range(n - 1):
        lhs[i, j] = b
        b *= p2
      lhs[i, n - 1] = sgn
      sgn *= -1
      rhs[i] = target.f(point)

    res, _ = mp.qr_solve(lhs, rhs)
    *coeffs, err = res
    return cls(coeffs=coeffs[::-1]), err

  @override
  def evaluate(self, x):
    y = 0
    x2 = x * x

    for coeff in self.coeffs:
      y *= x2
      y += coeff

    return y * x

  @override
  def evaluate_with_derivative(self, x) -> tuple[mpf, mpf]:
    q = 0
    dq = 0
    x2 = x * x

    for coeff in self.coeffs:
      dq = dq * x2 + q
      q = q * x2 + coeff

    return q * x, q + 2 * x2 * dq

  @override
  def differentiate(self) -> EvenPolynomial:
    n = len(self.coeffs)
    deriv_coeffs = [
      cast(mpf, (2 * (n - i) - 1) * coeff) for i, coeff in enumerate(self.coeffs)
    ]
    return EvenPolynomial(coeffs=deriv_coeffs)

  @override
  def to_c(self) -> str:
    if len(self.coeffs) == 0:
      return "double f(double x) {\n  return 0.0;\n}"
    if len(self.coeffs) == 1:
      return f"double f(double x) {{\n  return {self.coeffs[0]} * x;\n}}"

    lines = [
      "double f(double x) {",
      "  double xx = x * x;",
      f"  double y = {self.coeffs[0]};",
    ]

    for coeff in self.coeffs[1:]:
      lines.append(f"  y = y * xx + {coeff};")

    lines.append("  return y * x;")
    lines.append("}")
    return "\n".join(lines)


@dataclass(slots=True, frozen=True)
class EvenPolynomial(Approximator):
  coeffs: list[mpf]

  @classmethod
  @override
  def initialize_points(cls, n_terms: int, bound: Bound) -> list[mpf]:
    a, b, flipped = _validate_bound(bound)
    points = []
    for k in range(n_terms):
      phi = (k + 0.5) * mp.pi / (2 * n_terms)
      points.append(b * mp.sin(phi) if a == 0 else mp.hypot(a * mp.cos(phi), b * mp.sin(phi)))
    return [-x for x in reversed(points)] if flipped else points

  @classmethod
  @override
  def interpolate(cls, target: Function, n_terms: int, bound: Bound) -> tuple[Self, list[mpf]]:
    points = cls.initialize_points(n_terms, bound)
    lhs = mp.matrix(n_terms, n_terms)
    rhs = mp.matrix(n_terms, 1)

    for i, point in enumerate(points):
      b = mp.mpf(1)
      p2 = point * point
      for j in range(n_terms):
        lhs[i, j] = b
        b *= p2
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
      p2 = point * point
      for j in range(n - 1):
        lhs[i, j] = b
        b *= p2
      lhs[i, n - 1] = sgn
      sgn *= -1
      rhs[i] = target.f(point)

    res, _ = mp.qr_solve(lhs, rhs)
    *coeffs, err = res
    return cls(coeffs=coeffs[::-1]), err

  @override
  def evaluate(self, x: mpf) -> mpf:
    y = 0
    x2 = x * x

    for coeff in self.coeffs:
      y *= x2
      y += coeff

    return y

  @override
  def evaluate_with_derivative(self, x) -> tuple[mpf, mpf]:
    q = mp.mpf(0)
    dq = mp.mpf(0)
    x2 = x * x

    for coeff in self.coeffs:
      dq = dq * x2 + q
      q = q * x2 + coeff

    return q, 2 * x * dq

  @override
  def differentiate(self) -> OddPolynomial:
    n = len(self.coeffs)
    # Drop the constant term (last element in descending order)
    deriv_coeffs = [
      cast(mpf, (2 * (n - 1 - i)) * coeff) for i, coeff in enumerate(self.coeffs[:-1])
    ]
    return OddPolynomial(coeffs=deriv_coeffs)

  @override
  def to_c(self) -> str:
    if len(self.coeffs) == 0:
      return "double f(double x) {\n  return 0.0;\n}"
    if len(self.coeffs) == 1:
      return f"double f(double x) {{\n  return {self.coeffs[0]};\n}}"

    lines = [
      "double f(double x) {",
      "  double xx = x * x;",
      f"  double y = {self.coeffs[0]};",
    ]

    for coeff in self.coeffs[1:]:
      lines.append(f"  y = y * xx + {coeff};")

    lines.append("  return y;")
    lines.append("}")
    return "\n".join(lines)
