"""
Game screens package.
"""

from game.screens.menu import MenuScreen
from game.screens.play import PlayScreen
from game.screens.lab import LabScreen
from game.screens.pause import PauseScreen
from game.screens.result import ResultScreen

__all__ = [
    'MenuScreen', 'PlayScreen', 'LabScreen', 'PauseScreen', 'ResultScreen',
]