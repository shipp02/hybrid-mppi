# MIT License

# Copyright (c) Hongrui Zheng, Johannes Betz

# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:

# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.

# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

"""
Utility functions for the Kinematic MPPI waypoint tracker

Author: Hongrui Zheng, Johannes Betz, Ahmad Amine
"""
from functools import partial

import jax
import jax.numpy as jnp


@partial(jax.jit, static_argnames=('dt',))
def shift_sequence(seq, elapsed, fill, dt):
    """Device-resident equivalent of the NumPy warm-start interpolation."""
    grid = jnp.arange(seq.shape[0]) * dt
    return jax.vmap(
        lambda column, tail: jnp.interp(grid + elapsed, grid, column, right=tail),
        in_axes=(1, 0), out_axes=1,
    )(seq, fill)
