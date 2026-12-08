import pytest

from riichiskill.toy.engine import enumerate_game


@pytest.fixture(scope="session")
def en2():
    return enumerate_game(2, dora=False)


@pytest.fixture(scope="session")
def en3():
    return enumerate_game(3, dora=False)


@pytest.fixture(scope="session")
def en2d():
    return enumerate_game(2, dora=True)


@pytest.fixture(scope="session")
def en3d():
    return enumerate_game(3, dora=True)


@pytest.fixture(scope="session", params=["2p", "3p", "2p+指示牌", "3p+指示牌"])
def en_all(request, en2, en3, en2d, en3d):
    return {"2p": en2, "3p": en3, "2p+指示牌": en2d, "3p+指示牌": en3d}[request.param]
