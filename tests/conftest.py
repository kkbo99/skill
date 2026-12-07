import pytest

from dexdemo.config import Config
from dexdemo.control import Control


@pytest.fixture
def cfg():
    return Config.load("config/mock")


@pytest.fixture
def make():
    made = []

    def build(hold=True, authorize=True, **faults):
        c = Control(Config.load("config/mock"), faults=faults)
        made.append(c)
        c.start(authorize_mock=authorize, hold_tool=hold)
        return c
    yield build
    for c in made:
        c.close()
