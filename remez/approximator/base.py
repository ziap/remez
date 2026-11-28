from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
  from typing import Self
  from ..utils import Bound, Function
  from ..root import DualFunction

  from mpmath import mpf


@dataclass(slots=True, frozen=True)
class Approximator(ABC):
  @classmethod
  @abstractmethod
  def initialize_points(cls, n_terms: int, bound: Bound) -> list[mpf]:
    ...

  @classmethod
  @abstractmethod
  def interpolate(cls, target: Function, n_terms: int, bound: Bound) -> tuple[Self, list[mpf]]:
    ...

  @classmethod
  @abstractmethod
  def minimax_fit(cls, target: Function, points: list[mpf]) -> tuple[Self, mpf]:
    ...

  @abstractmethod
  def evaluate(self, x) -> mpf:
    ...

  @abstractmethod
  def evaluate_with_derivative(self, x) -> tuple[mpf, mpf]:
    ...

  @abstractmethod
  def differentiate(self) -> Approximator:
    ...

  @abstractmethod
  def to_c(self) -> str:
    ...

  def error(self, target: Function) -> DualFunction:
    def inner(x: mpf) -> tuple[mpf, mpf]:
      p, dp = self.evaluate_with_derivative(x)
      e = target.f(x) - p
      de = target.df(x) - dp
      return e, de

    return inner

  def error_derivative(self, target: Function) -> DualFunction:
    dpoly = self.differentiate()

    def inner(x: mpf) -> tuple[mpf, mpf]:
      p, dp = dpoly.evaluate_with_derivative(x)
      e = target.df(x) - p
      de = target.d2f(x) - dp
      return e, de

    return inner

  # TODO: weighted/relative error
  # TODO: to_c
