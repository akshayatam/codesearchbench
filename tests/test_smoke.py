from importlib.metadata import version


def test_package_installed() -> None:
    assert version("codesearchbench")


def test_project_importable() -> None:
    import codesearchbench

    assert codesearchbench is not None
