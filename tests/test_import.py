"""Import surface of the rumpy package."""


def test_import_rumpy():
    import rumpy

    assert rumpy.__name__ == "rumpy"


def test_matmul_exists():
    import rumpy

    assert hasattr(rumpy, "matmul")
    assert callable(rumpy.matmul)


def test_version_exists():
    import rumpy

    assert hasattr(rumpy, "__version__")
    assert isinstance(rumpy.__version__, str)
    assert rumpy.__version__
