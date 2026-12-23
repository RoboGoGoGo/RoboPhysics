"""Set NUMBA_DISABLE_JIT=1 to run the same kernels in the interpreter."""

try:
    from numba import get_num_threads, njit, prange
except ImportError:
    prange = range

    def get_num_threads():
        return 1

    def njit(**kwargs):
        return lambda fn: fn
