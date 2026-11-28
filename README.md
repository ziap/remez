# Remez

An Python implementation of the [Remez algorithm](https://en.wikipedia.org/wiki/Remez_algorithm)
for function approximation with (rational) polynomials.

## Example

Approximate `2^x` in the range `[-1, 1]` using a 4 terms (degree 3) polynomial:

```python
import sympy as sy
from mpmath import mp

from remez import remez, Function, Bound
from remez.approximator import Polynomial

mp.prec = 256

x = sy.Symbol('x')
target = Function.from_sympy(x, 2 ** x)

result = remez(target, Polynomial, Bound(-1, 1), 4)

result.to_c()
```

Gives

```c
double f(double x) {
  double y = 0.05753211202425809284892766500980290173245851496042209544869716064991120684908;
  y = y * x + 0.2499882529095849793232865495416863620061958612190180015430449908673303813067;
  y = y * x + 0.6924678879757419071510723349901970982675414850395779045513028393500887931509;
  y = y * x + 0.9987744242043856020902380337737642177671361472208166122576121196699991891767;
  return y;
}
```

Check out [more examples](examples).

## Features

- [x] Basic working version
- [x] Restricted even/odd polynomials
- [ ] Optimizing for relative error
- [ ] Rational polynomial approximation

## Improvements

- [ ] More robust solvers
- [ ] Replace sympy dependency for custom [automatic differentiation](https://github.com/ziap/autodiff)

## License

This project is licensed under the [MIT License](LICENSE).
