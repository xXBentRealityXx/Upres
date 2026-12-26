import pytest

from upres import components


@pytest.mark.parametrize("platform,driver,expected", [
    ("win32", 591, "cuda"), ("win32", 572, "directml"), ("win32", 0, "directml"),
    ("linux", 580, "cuda"), ("linux", 0, "cpu"), ("darwin", 0, "cpu")])
def test_runtime_choice(platform, driver, expected):
    assert components.runtime(platform, driver) == expected
