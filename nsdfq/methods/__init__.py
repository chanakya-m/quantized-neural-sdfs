from .base import CanonicalSDF, Method, Run, all_methods, get_method  # noqa: F401
from . import igr, digs, weidemaier, fgrid  # noqa: F401  (each adapter registers itself on import)
