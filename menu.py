"""
Main Menu Screen.
Play, AI Map Lab, Settings, Quit, model-status indicator.
"""

import pygame
from typing import Optional
from game.layout import (SCREEN_W, SCREEN_H, Colors, Rects, FONT_TITLE, FONT_LARGE,
                          FONT_MEDIUM, FONT_SMALL, Button, draw_panel, draw_text)
from ml.train_map import load_map_model
from ml.train_director import load_director_model


class MenuScreen:
    def __init__(self, screen_manager):
        self.manager = screen_manager
        self.buttons = []
        self._create_buttons()
        self.model_status = self._check_models()

    def _create_buttons(self):
        btn_w, btn_h = 300, 60
        center_x = SCREEN_W // 2 - btn_w // 2
        start_y = SCREEN_H // 2 - 100
        gap = 80

        self.buttons = [
            Button(
                pygame.Rect(center_x, start_y, btn_w, btn_h),
                "Play Game",
                lambda: self.manager.switch_screen('play'),
                font=FONT_LARGE
            ),
            Button(
                pygame.Rect(center_x, start_y + gap, btn_w, btn_h),
                "AI Map Lab",
                lambda: self.manager.switch_screen('lab'),
                font=FONT_LARGE
            ),
            Button(
                pygame.Rect(center_x, start_y + 2 * gap, btn_w, btn_h),
                "Settings",
                lambda: self.manager.switch_screen('settings'),
                font=FONT_LARGE
            ),
            Button(
                pygame.Rect(center_x, start_y + 3 * gap, btn_w, btn_h),
                "Quit",
                lambda: self.manager.quit(),
                font=FONT_LARGE
            ),
        ]

    def _check_models(self) -> str:
        """Check if ML models are loaded. Returns 'green', 'amber', or 'red'."""
        map_model = load_map_model()
        director_model = load_director_model()

        if map_model and director_model:
            return 'green'
        elif map_model or director_model:
            return 'amber'
        return 'red'

    def handle_event(self, event: pygame.event.Event):
        for btn in self.buttons:
            btn.handle_event(event)

        # Keyboard shortcuts
        if event.type == pygame.KEYDOWN:
            if event.key == pygame.K_1:
                self.manager.switch_screen('play')
            elif event.key == pygame.K_2:
                self.manager.switch_screen('lab')
            elif event.key == pygame.K_3:
                self.manager.switch_screen('settings')
            elif event.key == pygame.K_ESCAPE:
                self.manager.quit()

    def update(self, dt: float):
        pass

    def draw(self, surface: pygame.Surface):
        # Background
        surface.fill(Colors.BG_DARK)

        # Title
        draw_text(surface, "Evolve the Gauntlet", (SCREEN_W // 2, 120),
                  font=FONT_TITLE, color=Colors.TEXT_ACCENT, center=True)

        draw_text(surface, "AI-Driven Tower Defense", (SCREEN_W // 2, 170),
                  font=FONT_MEDIUM, color=Colors.TEXT_SECONDARY, center=True)

        # Model status indicator
        status_colors = {
            'green': Colors.MODEL_GREEN,
            'amber': Colors.MODEL_AMBER,
            'red': Colors.MODEL_RED,
        }
        status_text = {
            'green': "ML Models: Loaded",
            'amber': "ML Models: Fallback Mode",
            'red': "ML Models: Not Found",
        }

        indicator_x = SCREEN_W - 250
        indicator_y = 30
        color = status_colors[self.model_status]

        # Circle indicator
        pygame.draw.circle(surface, color, (indicator_x, indicator_y), 12)
        pygame.draw.circle(surface, Colors.BORDER, (indicator_x, indicator_y), 12, 2)

        draw_text(surface, status_text[self.model_status], (indicator_x + 20, indicator_y - 10),
                  font=FONT_SMALL, color=Colors.TEXT_SECONDARY)

        # Buttons
        for btn in self.buttons:
            btn.draw(surface)

        # Version/info
        draw_text(surface, "v0.1.0 | Press 1-4 for screens | ESC to quit",
                  (SCREEN_W // 2, SCREEN_H - 30), font=FONT_SMALL,
                  color=Colors.TEXT_DISABLED, center=True)