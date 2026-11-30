"""
Win/Lose Result Screen.
Stats, rating, Next map / Replay / Menu.
"""

import pygame
import csv
from pathlib import Path
from typing import Optional
from game.layout import (SCREEN_W, SCREEN_H, Colors, Rects, FONT_TITLE, FONT_LARGE,
                          FONT_MEDIUM, FONT_SMALL, Button, StarRating, draw_panel, draw_text)


class ResultScreen:
    def __init__(self, screen_manager, play_screen=None, victory: bool = False):
        self.manager = screen_manager
        self.play_screen = play_screen
        self.victory = victory
        self.rating = 0
        self._create_ui()

    def _create_ui(self):
        btn_w, btn_h = 200, 55
        center_x = SCREEN_W // 2 - btn_w // 2
        start_y = SCREEN_H // 2 + 50
        gap = 70

        self.buttons = [
            Button(pygame.Rect(center_x, start_y, btn_w, btn_h), "Next Map",
                   lambda: self.next_map(), font=FONT_LARGE),
            Button(pygame.Rect(center_x, start_y + gap, btn_w, btn_h), "Replay",
                   lambda: self.replay(), font=FONT_LARGE),
            Button(pygame.Rect(center_x, start_y + 2*gap, btn_w, btn_h), "Main Menu",
                   lambda: self.manager.switch_screen('menu'), font=FONT_LARGE),
        ]

        self.star_rating = StarRating(
            pygame.Rect(SCREEN_W // 2 - 100, SCREEN_H // 2 - 50, 200, 40),
            callback=lambda r: self.set_rating(r)
        )

    def set_rating(self, rating: int):
        self.rating = rating
        self.star_rating.rating = rating

        # Save to human_maps.csv if we have map info
        if self.play_screen and self.play_screen.sim:
            self._save_rating()

    def _save_rating(self):
        """Save rating and game results to human_maps.csv, waves.csv, runs.csv."""
        sim = self.play_screen.sim
        grid = self.play_screen.grid

        import hashlib
        grid_hash = hashlib.md5(grid.data.tobytes()).hexdigest()[:16]

        from algo.features import compute_features
        features = compute_features(grid)

        Path("data").mkdir(exist_ok=True)

        # Save to human_maps.csv
        human_maps_path = Path("data/human_maps.csv")
        map_id = f"human_{grid_hash}"

        row = {
            'map_id': map_id,
            'participant_id': 'local',
            'rating_1_5': self.rating,
            'director_mode': 'ml' if sim.adjust_factor != 1.0 else 'none',
            'victory': int(self.victory),
            'final_hp': sim.hp,
            'waves_survived': sim.wave_no,
            'final_coins': sim.coins,
        }
        row.update(features)
        row['quality_score'] = 0.5  # Placeholder

        file_exists = human_maps_path.exists()
        with open(human_maps_path, 'a', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=row.keys())
            if not file_exists:
                writer.writeheader()
            writer.writerow(row)

        # Save wave results to waves.csv
        if sim.last_wave_stats:
            waves_path = Path("data/waves.csv")
            ws = sim.last_wave_stats
            wave_row = {
                'game_id': f"{map_id}_game",
                'map_id': map_id,
                'bot_strategy': 'human',
                'bot_skill': 'human',
                'adjust_factor': sim.adjust_factor,
                'hp_lost_last': ws.hp_lost,
                'leaked_last': ws.enemies_leaked,
                'avg_ttk': ws.avg_ttk,
                'unspent_coins': ws.unspent_coins,
                'tower_count': ws.tower_count,
                'tower_value': ws.tower_value,
                'share_archer': ws.share_archer,
                'share_cannon': ws.share_cannon,
                'share_mage': ws.share_mage,
                'share_slow': ws.share_slow,
                'wave_no': ws.wave_no,
                'map_quality': 0.5,
                'struggled_next': 0,
            }
            file_exists = waves_path.exists()
            with open(waves_path, 'a', newline='') as f:
                writer = csv.DictWriter(f, fieldnames=wave_row.keys())
                if not file_exists:
                    writer.writeheader()
                writer.writerow(wave_row)

        # Save run results to runs.csv
        runs_path = Path("data/runs.csv")
        run_row = {
            'run_id': f"{map_id}_run",
            'map_id': map_id,
            'strategy': 'human',
            'skill': 'human',
            'seed': self.play_screen.seed,
            'enemies_total': sim.total_enemies_spawned,
            'enemies_leaked': sim.total_enemies_leaked,
            'final_hp': sim.hp,
            'waves_survived': sim.wave_no,
            'sim_seconds': sim.sim_time,
            'adjust_factor': sim.adjust_factor,
        }
        file_exists = runs_path.exists()
        with open(runs_path, 'a', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=run_row.keys())
            if not file_exists:
                writer.writeheader()
            writer.writerow(run_row)

    def next_map(self):
        """Generate a new random map and start playing."""
        from core.grid import create_random_grid
        from game.screens.play import PlayScreen

        new_grid = create_random_grid(blocked_prob=0.3)
        # Ensure valid
        from algo.bfs import is_valid_map
        from algo.astar import astar_path
        attempts = 0
        while not is_valid_map(new_grid) and attempts < 50:
            new_grid = create_random_grid(blocked_prob=0.3)
            attempts += 1

        play_screen = PlayScreen(self.manager, new_grid, seed=0)
        self.manager.screens['play'] = play_screen
        self.manager.switch_screen('play')

    def replay(self):
        """Replay the same map."""
        if self.play_screen:
            from game.screens.play import PlayScreen
            play_screen = PlayScreen(self.manager, self.play_screen.grid, seed=self.play_screen.seed)
            self.manager.screens['play'] = play_screen
            self.manager.switch_screen('play')

    def handle_event(self, event: pygame.event.Event):
        for btn in self.buttons:
            btn.handle_event(event)

        self.star_rating.handle_event(event)

        if event.type == pygame.KEYDOWN:
            if event.key == pygame.K_ESCAPE:
                self.manager.switch_screen('menu')
            elif event.key == pygame.K_n:
                self.next_map()
            elif event.key == pygame.K_r:
                self.replay()

    def update(self, dt: float):
        pass

    def draw(self, surface: pygame.Surface):
        surface.fill(Colors.BG_DARK)

        # Title
        title = "Victory!" if self.victory else "Defeat"
        title_color = Colors.HP_GREEN if self.victory else Colors.HP_RED
        draw_text(surface, title, (SCREEN_W // 2, 120),
                  font=FONT_TITLE, color=title_color, center=True)

        # Stats
        if self.play_screen and self.play_screen.sim:
            sim = self.play_screen.sim
            stats = [
                f"Waves Survived: {sim.wave_no} / 15",
                f"Final HP: {sim.hp} / 100",
                f"Final Coins: {sim.coins}",
                f"Enemies Killed: {sim.total_enemies_killed}",
                f"Enemies Leaked: {sim.total_enemies_leaked}",
                f"Total Enemies: {sim.total_enemies_spawned}",
                f"Time: {sim.sim_time:.1f}s",
                f"Difficulty Factor: {sim.adjust_factor:.2f}",
            ]

            y = 200
            for stat in stats:
                draw_text(surface, stat, (SCREEN_W // 2, y), font=FONT_MEDIUM,
                          color=Colors.TEXT_PRIMARY, center=True)
                y += 35

        # Star rating
        draw_text(surface, "Rate this map:", (SCREEN_W // 2, SCREEN_H // 2 - 80),
                  font=FONT_MEDIUM, color=Colors.TEXT_SECONDARY, center=True)
        self.star_rating.draw(surface)

        # Buttons
        for btn in self.buttons:
            btn.draw(surface)

        # Hint
        draw_text(surface, "N: Next Map | R: Replay | ESC: Menu",
                  (SCREEN_W // 2, SCREEN_H - 30), font=FONT_SMALL,
                  color=Colors.TEXT_DISABLED, center=True)