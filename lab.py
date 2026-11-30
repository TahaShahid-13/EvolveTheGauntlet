"""
AI Map Lab Screen.
Preview, legend, features panel, scores: rule / ML / hybrid,
candidate gallery, Generate new / Evolve 10 gens / Play this map,
fitness chart, 1-5 star rating saved to human_maps.csv.
"""

import pygame
import numpy as np
import threading
from typing import Optional, List
from core.grid import Grid
from algo.ga import run_ga, Individual
from algo.features import compute_features, FEATURE_NAMES
from ml.train_map import load_map_model, predict_single
from game.layout import (SCREEN_W, SCREEN_H, TILE_SIZE, GRID_W, GRID_H,
                          GRID_OFFSET_X, GRID_OFFSET_Y, Colors, Rects,
                          FONT_TITLE, FONT_LARGE, FONT_MEDIUM, FONT_SMALL,
                          Button, StarRating, ProgressBar, draw_panel, draw_text,
                          tile_to_screen)
from game.screens.menu import MenuScreen


class LabScreen:
    def __init__(self, screen_manager):
        self.manager = screen_manager
        self.current_map: Optional[Grid] = None
        self.current_features: dict = {}
        self.current_scores: dict = {}
        self.ml_model = load_map_model()
        self.candidates: List[Individual] = []
        self.generation = 0
        self.fitness_history: List[float] = []
        self.rating = 0

        self._create_ui()
        self.generate_new_map()

    def _create_ui(self):
        """Create UI elements."""
        # Buttons
        btn_w, btn_h = 180, 45
        left_x = 20
        right_x = SCREEN_W - btn_w - 20
        top_y = 100
        gap = 60

        self.buttons = [
            Button(pygame.Rect(left_x, top_y, btn_w, btn_h), "Generate New",
                   lambda: self.generate_new_map(), font=FONT_MEDIUM),
            Button(pygame.Rect(left_x, top_y + gap, btn_w, btn_h), "Evolve 10 Gens",
                   lambda: self.evolve_generations(10), font=FONT_MEDIUM),
            Button(pygame.Rect(left_x, top_y + 2*gap, btn_w, btn_h), "Play This Map",
                   lambda: self.play_current_map(), font=FONT_MEDIUM),
            Button(pygame.Rect(left_x, top_y + 3*gap, btn_w, btn_h), "Back to Menu",
                   lambda: self.manager.switch_screen('menu'), font=FONT_MEDIUM),
        ]

        # Star rating
        self.star_rating = StarRating(
            pygame.Rect(right_x, top_y + 3*gap, 150, 30),
            callback=lambda r: self.set_rating(r)
        )

        # Fitness chart area
        self.chart_rect = pygame.Rect(right_x, 100, 300, 200)

    def generate_new_map(self):
        """Generate a new random valid map."""
        from algo.ga import create_random_individual
        from algo.bfs import is_valid_map
        from algo.astar import astar_path

        for _ in range(100):
            ind = create_random_individual(0)
            if ind.valid and len(ind.route) >= 20:
                self.current_map = ind.grid
                self.current_features = ind.features
                self._compute_scores()
                self.candidates = [ind]
                self.generation = 0
                self.fitness_history = [ind.fitness]
                self.rating = 0
                self.star_rating.rating = 0
                return

        # Fallback
        self.current_map = Grid()
        self.current_features = compute_features(self.current_map)
        self._compute_scores()

    def evolve_generations(self, n_gens: int = 10):
        """Run GA for n generations in a background thread."""
        if not self.current_map or hasattr(self, '_ga_thread') and self._ga_thread and self._ga_thread.is_alive():
            return

        self._ga_running = True
        self._ga_thread = threading.Thread(target=self._run_ga_thread, args=(n_gens,), daemon=True)
        self._ga_thread.start()

    def _run_ga_thread(self, n_gens: int):
        """Background thread for GA evolution."""
        try:
            # Create initial population from current map + random
            from algo.ga import initialize_population, Individual
            population = initialize_population(self.generation, self.ml_model)

            # Replace first with current map if valid
            if self.candidates and self.candidates[0].valid:
                population[0] = self.candidates[0]

            best_overall = None
            for gen in range(n_gens):
                if not self._ga_running:
                    break

                population.sort(key=lambda ind: ind.fitness, reverse=True)
                best = population[0]

                if best_overall is None or best.fitness > best_overall.fitness:
                    best_overall = best

                # Update UI state (thread-safe via queue or direct - we'll use direct since it's simple)
                self.fitness_history.append(best.fitness)
                self.generation += 1

                # Create next generation
                from algo.ga import tournament_selection, crossover, mutate, ELITISM, POPULATION_SIZE
                new_pop = []

                # Elitism
                for i in range(ELITISM):
                    elite = Individual(best.grid.copy(), self.generation)
                    elite.fitness = best.fitness
                    elite.rule_score = best.rule_score
                    elite.ml_quality = best.ml_quality
                    elite.diversity = best.diversity
                    elite.features = best.features
                    elite.valid = best.valid
                    elite.route = best.route
                    new_pop.append(elite)

                # Fill rest
                while len(new_pop) < POPULATION_SIZE:
                    p1 = tournament_selection(population)
                    p2 = tournament_selection(population)
                    c1, c2 = crossover(p1, p2)
                    c1 = mutate(c1)
                    c2 = mutate(c2)
                    c1.generation = self.generation
                    c2.generation = self.generation
                    c1.evaluate(self.ml_model, new_pop)
                    c2.evaluate(self.ml_model, new_pop)
                    if c1.valid:
                        new_pop.append(c1)
                    if len(new_pop) < POPULATION_SIZE and c2.valid:
                        new_pop.append(c2)

                population = new_pop[:POPULATION_SIZE]

            # Update current map to best
            if best_overall:
                self.current_map = best_overall.grid
                self.current_features = best_overall.features
                self.current_scores = {
                    'rule': best_overall.rule_score,
                    'ml': best_overall.ml_quality,
                    'hybrid': best_overall.fitness,
                }
                self.candidates = population[:5]  # Top 5
        finally:
            self._ga_running = False

    def stop_ga(self):
        """Stop the GA thread."""
        self._ga_running = False
        if hasattr(self, '_ga_thread') and self._ga_thread:
            self._ga_thread.join(timeout=1.0)

    def play_current_map(self):
        """Switch to play screen with current map."""
        if self.current_map:
            from game.screens.play import PlayScreen
            play_screen = PlayScreen(self.manager, self.current_map, seed=0)
            self.manager.screens['play'] = play_screen
            self.manager.switch_screen('play')

    def set_rating(self, rating: int):
        """Save star rating to human_maps.csv."""
        self.rating = rating
        self.star_rating.rating = rating

        # Save to human_maps.csv
        import csv
        from pathlib import Path
        from algo.features import features_to_array

        Path("data").mkdir(exist_ok=True)
        file_path = Path("data/human_maps.csv")

        # Compute grid hash
        import hashlib
        grid_hash = hashlib.md5(self.current_map.data.tobytes()).hexdigest()[:16]

        row = {
            'map_id': f"human_{grid_hash}",
            'participant_id': 'local',
            'rating_1_5': rating,
            'director_mode': 'none',
        }
        row.update(self.current_features)
        row['quality_score'] = self.current_scores.get('hybrid', 0.5)

        file_exists = file_path.exists()
        with open(file_path, 'a', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=row.keys())
            if not file_exists:
                writer.writeheader()
            writer.writerow(row)

    def _compute_scores(self):
        """Compute rule, ML, and hybrid scores for current map."""
        if not self.current_features:
            return

        # Rule score (simplified)
        route_len = self.current_features['route_length']
        turns = self.current_features['num_turns']
        buildable = self.current_features['buildable_near_route']

        from algo.ga import W_ROUTE_LEN, W_TURNS, W_BUILDABLE
        rule = (min(route_len/60, 1)*W_ROUTE_LEN +
                min(turns/12, 1)*W_TURNS +
                min(buildable/120, 1)*W_BUILDABLE)

        # ML score
        ml = 0.5
        if self.ml_model:
            ml = predict_single(self.ml_model, self.current_map)

        # Hybrid
        from algo.ga import W_RULE, W_ML, W_DIVERSITY
        hybrid = W_RULE * rule + W_ML * ml + W_DIVERSITY * 0.5

        self.current_scores = {
            'rule': rule,
            'ml': ml,
            'hybrid': hybrid,
        }

    def handle_event(self, event: pygame.event.Event):
        for btn in self.buttons:
            btn.handle_event(event)

        self.star_rating.handle_event(event)

        if event.type == pygame.KEYDOWN:
            if event.key == pygame.K_ESCAPE:
                self.manager.switch_screen('menu')
            elif event.key == pygame.K_g:
                self.generate_new_map()
            elif event.key == pygame.K_e:
                self.evolve_generations(10)
            elif event.key == pygame.K_p:
                self.play_current_map()

    def update(self, dt: float):
        pass

    def draw(self, surface: pygame.Surface):
        surface.fill(Colors.BG_DARK)

        # Title
        draw_text(surface, "AI Map Lab", (SCREEN_W // 2, 40),
                  font=FONT_TITLE, color=Colors.TEXT_ACCENT, center=True)

        # Left: Map preview
        self._draw_map_preview(surface)

        # Center: Features and scores
        self._draw_features_panel(surface)

        # Right: Candidate gallery and fitness chart
        self._draw_candidates(surface)
        self._draw_fitness_chart(surface)

        # Buttons
        for btn in self.buttons:
            btn.draw(surface)

        # Star rating
        draw_text(surface, "Rate this map:", (SCREEN_W - 320, 100 + 3*60 - 25),
                  font=FONT_SMALL, color=Colors.TEXT_SECONDARY)
        self.star_rating.draw(surface)

        # Generation info
        gen_text = f"Generation: {self.generation} | Best Fitness: {max(self.fitness_history) if self.fitness_history else 0:.3f}"
        draw_text(surface, gen_text, (SCREEN_W // 2, SCREEN_H - 30),
                  font=FONT_SMALL, color=Colors.TEXT_SECONDARY, center=True)

    def _draw_map_preview(self, surface: pygame.Surface):
        """Draw mini map preview."""
        preview_size = 400
        preview_x = 20
        preview_y = 100
        tile_size = preview_size // GRID_W

        # Background
        preview_rect = pygame.Rect(preview_x, preview_y, preview_size, preview_size)
        draw_panel(surface, preview_rect)

        if not self.current_map:
            return

        for y in range(GRID_H):
            for x in range(GRID_W):
                pos = (x, y)
                rect = pygame.Rect(preview_x + x * tile_size,
                                   preview_y + y * tile_size,
                                   tile_size, tile_size)

                if pos == (0, GRID_H//2):  # Spawn
                    color = Colors.TILE_SPAWN
                elif pos == (GRID_W-1, GRID_H//2):  # Base
                    color = Colors.TILE_BASE
                elif pos in getattr(self, 'path', []):
                    color = Colors.TILE_PATH
                elif self.current_map.is_blocked(pos):
                    color = Colors.TILE_BLOCKED
                else:
                    color = Colors.TILE_BUILDABLE

                pygame.draw.rect(surface, color, rect)
                pygame.draw.rect(surface, Colors.BORDER, rect, 1)

    def _draw_features_panel(self, surface: pygame.Surface):
        """Draw features and scores panel."""
        panel_x = 450
        panel_y = 100
        panel_w = 400
        panel_h = 400

        panel_rect = pygame.Rect(panel_x, panel_y, panel_w, panel_h)
        draw_panel(surface, panel_rect)

        y = panel_y + 20

        # Features
        draw_text(surface, "Map Features", (panel_x + 20, y), font=FONT_LARGE, color=Colors.TEXT_ACCENT)
        y += 35

        for name in FEATURE_NAMES:
            value = self.current_features.get(name, 0)
            text = f"{name}: {value:.2f}"
            draw_text(surface, text, (panel_x + 20, y), font=FONT_SMALL, color=Colors.TEXT_PRIMARY)
            y += 22

        y += 20

        # Scores
        draw_text(surface, "Scores", (panel_x + 20, y), font=FONT_LARGE, color=Colors.TEXT_ACCENT)
        y += 35

        score_labels = [
            ('Rule Score', 'rule', Colors.TOWER_ARCHER),
            ('ML Quality', 'ml', Colors.TOWER_MAGE),
            ('Hybrid Fitness', 'hybrid', Colors.TEXT_ACCENT),
        ]

        for label, key, color in score_labels:
            value = self.current_scores.get(key, 0)
            # Progress bar
            bar_rect = pygame.Rect(panel_x + 20, y, 200, 20)
            bar = ProgressBar(bar_rect, value, label, color)
            bar.draw(surface)
            y += 30

    def _draw_candidates(self, surface: pygame.Surface):
        """Draw candidate gallery."""
        if not self.candidates:
            return

        start_x = SCREEN_W - 320
        start_y = 350
        card_w = 90
        card_h = 90
        gap = 10

        draw_text(surface, "Top Candidates", (start_x, start_y - 25),
                  font=FONT_MEDIUM, color=Colors.TEXT_ACCENT)

        for i, ind in enumerate(self.candidates[:5]):
            col = i % 3
            row = i // 3
            x = start_x + col * (card_w + gap)
            y = start_y + row * (card_h + gap)

            card_rect = pygame.Rect(x, y, card_w, card_h)
            draw_panel(surface, card_rect)

            # Mini grid
            tile_size = card_w // GRID_W
            for gy in range(GRID_H):
                for gx in range(GRID_W):
                    pos = (gx, gy)
                    rect = pygame.Rect(x + gx * tile_size, y + gy * tile_size, tile_size, tile_size)
                    if pos == (0, GRID_H//2):
                        color = Colors.TILE_SPAWN
                    elif pos == (GRID_W-1, GRID_H//2):
                        color = Colors.TILE_BASE
                    elif ind.grid.is_blocked(pos):
                        color = Colors.TILE_BLOCKED
                    else:
                        color = Colors.TILE_BUILDABLE
                    pygame.draw.rect(surface, color, rect)

            # Fitness label
            fit_text = FONT_SMALL.render(f"F: {ind.fitness:.2f}", True, Colors.TEXT_ACCENT)
            surface.blit(fit_text, (x + 2, y + card_h - 18))

    def _draw_fitness_chart(self, surface: pygame.Surface):
        """Draw fitness history chart."""
        if not self.fitness_history:
            return

        rect = self.chart_rect
        draw_panel(surface, rect)

        draw_text(surface, "Fitness History", (rect.centerx, rect.y + 15),
                  font=FONT_MEDIUM, color=Colors.TEXT_ACCENT, center=True)

        # Draw line chart
        if len(self.fitness_history) > 1:
            max_fit = max(self.fitness_history) if self.fitness_history else 1
            min_fit = min(self.fitness_history) if self.fitness_history else 0
            fit_range = max_fit - min_fit if max_fit != min_fit else 1

            points = []
            for i, fit in enumerate(self.fitness_history):
                x = rect.x + 20 + int((i / max(1, len(self.fitness_history)-1)) * (rect.width - 40))
                y = rect.bottom - 20 - int(((fit - min_fit) / fit_range) * (rect.height - 60))
                points.append((x, y))

            if len(points) > 1:
                pygame.draw.lines(surface, Colors.TEXT_ACCENT, False, points, 2)
                for pt in points:
                    pygame.draw.circle(surface, Colors.TEXT_ACCENT, pt, 3)