"""Import surface of the rumpy package."""


def test_import_nrumpy():
    import nrumpy

    assert nrumpy.__name__ == "nrumpy"


def test_matmul_exists():
    import nrumpy

    assert hasattr(nrumpy, "matmul")
    assert callable(nrumpy.matmul)


def test_version_exists():
    import nrumpy

    assert hasattr(nrumpy, "__version__")
    assert isinstance(nrumpy.__version__, str)
    assert nrumpy.__version__
