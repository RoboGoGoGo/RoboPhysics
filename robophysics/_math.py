"""Three-dimensional vector and matrix operations."""

from ._backend import njit


# Fixed-size tuples keep the three-vector arithmetic in registers in compiled
# mode. Avoid allocating NumPy temporaries inside the body and ancestor loops.
@njit(cache=True)
def _vec(a):
    return a[0], a[1], a[2]


@njit(cache=True)
def _cross(a, b):
    return a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]


@njit(cache=True)
def _dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


@njit(cache=True)
def _add(a, b):
    return a[0] + b[0], a[1] + b[1], a[2] + b[2]


@njit(cache=True)
def _scale(a, s):
    return a[0] * s, a[1] * s, a[2] * s


@njit(cache=True)
def _mv(A, v):
    return _dot(A[0], v), _dot(A[1], v), _dot(A[2], v)


@njit(cache=True)
def _transpose(A):
    return ((A[0][0], A[1][0], A[2][0]), (A[0][1], A[1][1], A[2][1]), (A[0][2], A[1][2], A[2][2]))


@njit(cache=True)
def _mul(A, B):
    T = _transpose(B)
    return _mv(T, A[0]), _mv(T, A[1]), _mv(T, A[2])
