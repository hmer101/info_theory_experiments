"""Apply CLI thread settings before loading numerical libraries."""

import os

_threads = os.environ.get('INFO_THEORY_BLAS_THREADS', '2')
os.environ['OPENBLAS_NUM_THREADS'] = _threads
os.environ['OMP_NUM_THREADS'] = _threads

from info_theory.cli import main
