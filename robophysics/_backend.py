"""Set NUMBA_DISABLE_JIT=1 to run the same kernels in the interpreter."""

try:
    from numba import njit, prange
except ImportError:
    prange = range

    def njit(**kwargs):
        return lambda fn: fn
