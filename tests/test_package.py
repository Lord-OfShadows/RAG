import minirag


def test_version_is_defined():
    assert isinstance(minirag.__version__, str)
    assert minirag.__version__.count(".") == 2
