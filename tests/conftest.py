"""Skip extension tests when the compiled module has not been built.

Maturin installs this mixed project as ``nrumpy.rumpy_core``. A top-level
``rumpy_core`` is accepted as well.
"""

import importlib.util

import pytest

_EXTENSION_NAMES = ("nrumpy.rumpy_core", "rumpy_core")
_SKIP_REASON = (
    "nrumpy.rumpy_core is not built. From the repository root run "
    "`maturin develop --release`."
)


def _extension_ready() -> bool:
    """Return whether either compiled module name can be imported."""
    for name in _EXTENSION_NAMES:
        try:
            if importlib.util.find_spec(name) is not None:
                return True
        except ImportError:
            continue
    return False


_EXTENSION_READY = _extension_ready()


def pytest_configure(config: pytest.Config) -> None:
    """Register the marker that selects tests of the compiled extension."""
    config.addinivalue_line(
        "markers",
        "needs_core: test calls the compiled rumpy_core extension",
    )


def pytest_collection_modifyitems(
    config: pytest.Config, items: list[pytest.Item]
) -> None:
    """Skip ``needs_core`` tests when neither compiled module can be found."""
    del config
    if _EXTENSION_READY:
        return
    skip = pytest.mark.skip(reason=_SKIP_REASON)
    for item in items:
        if item.get_closest_marker("needs_core") is not None:
            item.add_marker(skip)
