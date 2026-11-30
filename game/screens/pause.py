"""
Pause/Settings Screen.
Resume, restart wave, quit; volume, director ML/Rules, show ranges, colour-blind palette with shapes, quality read-out.
"""

import pygame
from typing import Optional
from game.layout import (SCREEN_W, SCREEN_H, Colors, Rects, FONT_TITLE, FONT_LARGE,
                          FONT_MEDIUM, FONT_SMALL, Button, Checkbox, Slider, draw_panel, draw_text)


class PauseScreen:
    def __init__(self, screen_manager, play_screen=None):
        self.manager = screen_manager
        self.play_screen = play_screen
        self._create_ui()

    def _create_ui(self):
        center_x = SCREEN_W // 2 - 150
        start_y = 150
        gap = 60
        btn_w, btn_h = 300, 50

        self.buttons = [
            Button(pygame.Rect(center_x, start_y, btn_w, btn_h), "Resume",
                   lambda: self.resume(), font=FONT_LARGE),
            Button(pygame.Rect(center_x, start_y + gap, btn_w, btn_h), "Restart Wave",
                   lambda: self.restart_wave(), font=FONT_LARGE),
            Button(pygame.Rect(center_x, start_y + 2*gap, btn_w, btn_h), "Settings",
                   lambda: self.show_settings(), font=FONT_LARGE),
            Button(pygame.Rect(center_x, start_y + 3*gap, btn_w, btn_h), "Quit to Menu",
                   lambda: self.quit_to_menu(), font=FONT_LARGE),
        ]

        # Settings panel (initially hidden)
        self.show_settings_panel = False
        self._create_settings()

    def _create_settings(self):
        """Create settings controls."""
        sx = SCREEN_W // 2 - 200
        sy = 150
        gap = 50

        self.settings_controls = [
            Checkbox(pygame.Rect(sx, sy, 24, 24), "Show Tower Ranges",
                     checked=True, callback=lambda v: self.set_show_ranges(v)),
            Checkbox(pygame.Rect(sx, sy + gap, 24, 24), "Colour-blind Mode (Shapes)",
                     checked=False, callback=lambda v: self.set_colourblind(v)),
            Checkbox(pygame.Rect(sx, sy + 2*gap, 24, 24), "Director: ML",
                     checked=True, callback=lambda v: self.set_director_ml(v)),
            Checkbox(pygame.Rect(sx, sy + 3*gap, 24, 24), "Director: Rules",
                     checked=False, callback=lambda v: self.set_director_rules(v)),

            Slider(pygame.Rect(sx, sy + 4*gap, 300, 30), 0.0, 1.0, 0.7,
                   "Master Volume", callback=lambda v: self.set_volume(v)),
            Slider(pygame.Rect(sx, sy + 5*gap, 300, 30), 0.0, 1.0, 0.5,
                   "SFX Volume", callback=lambda v: self.set_sfx_volume(v)),
            Slider(pygame.Rect(sx, sy + 6*gap, 300, 30), 0.0, 1.0, 0.5,
                   "Music Volume", callback=lambda v: self.set_music_volume(v)),
        ]

        self.close_settings_btn = Button(
            pygame.Rect(sx, sy + 7*gap, 150, 40), "Close Settings",
            lambda: self.hide_settings(), font=FONT_MEDIUM
        )

    def resume(self):
        self.manager.switch_screen('play')

    def restart_wave(self):
        if self.play_screen:
            self.play_screen.sim.wave_state = None
            self.play_screen.sim.wave_no -= 1
            self.play_screen.sim.hp += self.play_screen.sim.last_wave_stats.hp_lost if self.play_screen.sim.last_wave_stats else 0
            self.play_screen.sim.coins -= self.play_screen.sim.last_wave_stats.coins_earned if self.play_screen.sim.last_wave_stats else 0
        self.resume()

    def show_settings(self):
        self.show_settings_panel = True

    def hide_settings(self):
        self.show_settings_panel = False

    def quit_to_menu(self):
        self.manager.switch_screen('menu')

    def set_show_ranges(self, value: bool):
        if self.play_screen:
            self.play_screen.show_ranges = value

    def set_colourblind(self, value: bool):
        # Would apply color-blind palette
        pass

    def set_director_ml(self, value: bool):
        # Toggle director mode
        pass

    def set_director_rules(self, value: bool):
        # Toggle director mode
        pass

    def set_volume(self, value: float):
        pygame.mixer.music.set_volume(value)

    def set_sfx_volume(self, value: float):
        pass

    def set_music_volume(self, value: float):
        pass

    def handle_event(self, event: pygame.event.Event):
        if self.show_settings_panel:
            for control in self.settings_controls:
                control.handle_event(event)
            self.close_settings_btn.handle_event(event)
        else:
            for btn in self.buttons:
                btn.handle_event(event)

        if event.type == pygame.KEYDOWN:
            if event.key == pygame.K_ESCAPE:
                if self.show_settings_panel:
                    self.hide_settings()
                else:
                    self.resume()
            elif event.key == pygame.K_r:
                self.restart_wave()

    def update(self, dt: float):
        pass

    def draw(self, surface: pygame.Surface):
        # Semi-transparent overlay
        overlay = pygame.Surface((SCREEN_W, SCREEN_H), pygame.SRCALPHA)
        overlay.fill((0, 0, 0, 180))
        surface.blit(overlay, (0, 0))

        if self.show_settings_panel:
            # Settings panel
            panel_rect = pygame.Rect(SCREEN_W // 2 - 220, 130, 440, 500)
            draw_panel(surface, panel_rect)

            draw_text(surface, "Settings", (SCREEN_W // 2, 160),
                      font=FONT_TITLE, color=Colors.TEXT_ACCENT, center=True)

            for control in self.settings_controls:
                control.draw(surface)

            self.close_settings_btn.draw(surface)

            # Quality readout
            if self.play_screen and self.play_screen.sim.last_wave_stats:
                ws = self.play_screen.sim.last_wave_stats
                quality_text = [
                    f"Map Quality: {getattr(self.play_screen.sim, 'map_quality', 0.5):.2f}",
                    f"Last Wave HP Lost: {ws.hp_lost}",
                    f"Last Wave Leaked: {ws.enemies_leaked}",
                    f"Tower Value: {ws.tower_value}",
                    f"Adjust Factor: {self.play_screen.sim.adjust_factor:.2f}",
                ]
                y = panel_rect.bottom - 150
                for line in quality_text:
                    draw_text(surface, line, (panel_rect.x + 20, y), font=FONT_SMALL, color=Colors.TEXT_SECONDARY)
                    y += 22
        else:
            # Pause menu
            panel_rect = pygame.Rect(SCREEN_W // 2 - 170, 130, 340, 360)
            draw_panel(surface, panel_rect)

            draw_text(surface, "Paused", (SCREEN_W // 2, 160),
                      font=FONT_TITLE, color=Colors.TEXT_ACCENT, center=True)

            for btn in self.buttons:
                btn.draw(surface)

            # Hint
            draw_text(surface, "ESC: Resume | R: Restart Wave",
                      (SCREEN_W // 2, SCREEN_H - 50), font=FONT_SMALL,
                      color=Colors.TEXT_DISABLED, center=True)