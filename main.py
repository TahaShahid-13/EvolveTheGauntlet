"""
Main game entry point.
Screen manager, game loop, initialization.
"""

import pygame
import sys
from typing import Dict, Optional

from game.layout import SCREEN_W, SCREEN_H, FPS, init_fonts
from game.screens.menu import MenuScreen
from game.screens.play import PlayScreen
from game.screens.lab import LabScreen
from game.screens.pause import PauseScreen
from game.screens.result import ResultScreen


class ScreenManager:
    """Manages screen transitions and game loop."""

    def __init__(self):
        pygame.init()
        pygame.display.set_caption("Evolve the Gauntlet")
        self.screen = pygame.display.set_mode((SCREEN_W, SCREEN_H))
        self.clock = pygame.time.Clock()
        self.running = True

        # Initialize fonts
        init_fonts()

        # Screens
        self.screens: Dict[str, object] = {}
        self.current_screen: Optional[str] = None
        self.current_screen_obj: Optional[object] = None

        # Create screens
        self.screens['menu'] = MenuScreen(self)
        self.screens['lab'] = LabScreen(self)
        # Play screen created dynamically with map
        # Pause/Result created dynamically

        self.switch_screen('menu')

    def switch_screen(self, screen_name: str, **kwargs):
        """Switch to a different screen."""
        if screen_name == 'play':
            # Create new play screen with optional grid
            from core.grid import Grid, create_random_grid
            grid = kwargs.get('grid')
            seed = kwargs.get('seed', 0)
            if grid is None:
                grid = create_random_grid()
            self.screens['play'] = PlayScreen(self, grid, seed)
            screen_obj = self.screens['play']
        elif screen_name == 'pause':
            play_screen = self.screens.get('play')
            self.screens['pause'] = PauseScreen(self, play_screen)
            screen_obj = self.screens['pause']
        elif screen_name == 'result':
            play_screen = self.screens.get('play')
            victory = kwargs.get('victory', False)
            self.screens['result'] = ResultScreen(self, play_screen, victory)
            screen_obj = self.screens['result']
        else:
            screen_obj = self.screens.get(screen_name)

        if screen_obj:
            self.current_screen = screen_name
            self.current_screen_obj = screen_obj
        else:
            print(f"Warning: Screen '{screen_name}' not found")

    def quit(self):
        self.running = False

    def handle_events(self):
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self.quit()
            elif self.current_screen_obj and hasattr(self.current_screen_obj, 'handle_event'):
                self.current_screen_obj.handle_event(event)

    def update(self, dt: float):
        # Check for game over in play screen
        if self.current_screen == 'play' and self.current_screen_obj:
            play_screen = self.current_screen_obj
            if play_screen.sim.done:
                victory = play_screen.sim.victory
                self.switch_screen('result', victory=victory)
                return

        if self.current_screen_obj and hasattr(self.current_screen_obj, 'update'):
            self.current_screen_obj.update(dt)

    def draw(self):
        if self.current_screen_obj and hasattr(self.current_screen_obj, 'draw'):
            self.current_screen_obj.draw(self.screen)
        pygame.display.flip()

    def run(self):
        """Main game loop."""
        while self.running:
            dt = self.clock.tick(FPS) / 1000.0  # Convert to seconds

            self.handle_events()
            self.update(dt)
            self.draw()

        pygame.quit()
        sys.exit()


def main():
    """Entry point."""
    manager = ScreenManager()
    manager.run()


if __name__ == "__main__":
    main()