"""CycloViz: interactive WebGL2/Canvas2D cyclostationarity visualizer and FastAPI server."""

from .backend import active_backend, backend_info, has_native

__version__ = "0.2.0"
__all__ = ["__version__", "active_backend", "backend_info", "has_native"]
