"""RouteReceipt — fidelity receipts for local sparse-MoE speed claims."""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("routereceipt")
except PackageNotFoundError:
    # Imported from a source checkout that was never installed.
    __version__ = "0.1.0"

__all__ = ["__version__"]
