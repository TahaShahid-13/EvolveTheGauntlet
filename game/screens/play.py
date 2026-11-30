"""
Gameplay Screen.
HUD: HP bar, coins, wave n/15, 1x/2x/pause, map grid with ghost tower,
tower shop, selected-tower panel with Upgrade/Sell, next-wave preview + Start wave,
range circle, message bar.
"""

import pygame
import threading
from typing import Optional, List, Tuple, Callable
from core.grid import Grid, SPAWN_POS, BASE_POS
from core.sim import Simulation, create_simulation
from core.tower import TOWER_TYPES, TOWER_TYPE_LIST, get_tower_cost, get_upgrade_cost
from game.layout import (SCREEN_W, SCREEN_H, TILE_SIZE, GRID_W, GRID_H,
                          GRID_OFFSET_X, GRID_OFFSET_Y, Colors, Rects,
                          FONT_TITLE, FONT_LARGE, FONT_MEDIUM, FONT_SMALL,
                          Button, draw_panel, draw_text, tile_to_screen,
                          screen_to_tile, is_in_grid,
                          SHOP_CARD_W, SHOP_CARD_H, SHOP_START_X, SHOP_START_Y,
                          SHOP_CARD_GAP, SHOP_CARD_PADDING_TOP, SHOP_CARD_PADDING_BOTTOM,
                          SHOP_ICON_DIAMETER, SHOP_GAP_AFTER_ICON, SHOP_NAME_HEIGHT,
                          SHOP_STATS_LINE_HEIGHT, SHOP_COST_HEIGHT, SHOP_GAP_BETWEEN_STATS_AND_COST)
from algo.astar import astar_path

# Load director model for difficulty adjustment
def load_director() -> Optional[Callable]:
    """Load trained director model and return director function."""
    try:
        from ml.train_director import load_director_model, create_director_fn
        model_dict = load_director_model()
        if model_dict:
            return create_director_fn(model_dict)
    except Exception:
        pass
    return None


class PlayScreen:
    def __init__(self, screen_manager, grid: Grid = None, seed: int = 0, director: Callable = None):
        self.manager = screen_manager
        self.grid = grid or Grid()
        self.seed = seed

        # Load director if not provided
        if director is None:
            director = load_director()

        # Create simulation with director
        self.sim = create_simulation(self.grid, seed=seed, director=director)

        # UI State
        self.selected_tower_type: Optional[str] = None
        self.ghost_pos: Optional[Tuple[int, int]] = None
        self.selected_tower: Optional[object] = None  # Tower instance
        self.speed_multiplier = 1.0
        self.paused = False
        self.show_ranges = True
        self.message = ""
        self.message_timer = 0.0

        # Pre-compute path for drawing
        self.path = self.sim.path

        # Create UI buttons
        self._create_buttons()

        # Tower shop cards (vertical in right panel)
        self.shop_cards = self._create_shop_cards()

    def _create_buttons(self):
        """Create gameplay buttons."""
        # Speed controls (in TOP_BAR right side)
        btn_w = (Rects.SPEED_BUTTONS.width - 10) // 3
        self.speed_buttons = [
            Button(pygame.Rect(Rects.SPEED_BUTTONS.x, Rects.SPEED_BUTTONS.y, btn_w, 30), "1x",
                   lambda: self.set_speed(1.0), font=FONT_SMALL),
            Button(pygame.Rect(Rects.SPEED_BUTTONS.x + btn_w + 5, Rects.SPEED_BUTTONS.y, btn_w, 30), "2x",
                   lambda: self.set_speed(2.0), font=FONT_SMALL),
            Button(pygame.Rect(Rects.SPEED_BUTTONS.x + 2*(btn_w + 5), Rects.SPEED_BUTTONS.y, btn_w + 5, 30), "Pause",
                   lambda: self.toggle_pause(), font=FONT_SMALL),
        ]

        # Start wave button (in BOTTOM_BAR)
        self.start_wave_btn = Button(
            Rects.START_WAVE_BTN,
            "Start Wave",
            lambda: self.start_wave(),
            font=FONT_LARGE
        )

        # Tower panel buttons (upgrade/sell) - positioned in tower panel area
        self.upgrade_btn = Button(
            pygame.Rect(Rects.TOWER_PANEL_X, Rects.TOWER_PANEL_START_Y + 200, Rects.TOWER_PANEL_W // 2 - 5, 35),
            "Upgrade",
            lambda: self.upgrade_selected(),
            font=FONT_SMALL
        )
        self.sell_btn = Button(
            pygame.Rect(Rects.TOWER_PANEL_X + Rects.TOWER_PANEL_W // 2 + 5, Rects.TOWER_PANEL_START_Y + 200, Rects.TOWER_PANEL_W // 2 - 5, 35),
            "Sell",
            lambda: self.sell_selected(),
            font=FONT_SMALL
        )

    def _create_shop_cards(self) -> List[dict]:
        """Create tower shop card rectangles (vertical in right panel)."""
        cards = []
        for i, ttype in enumerate(TOWER_TYPE_LIST):
            x = SHOP_START_X
            y = SHOP_START_Y + i * (SHOP_CARD_H + SHOP_CARD_GAP)
            cards.append({
                'type': ttype,
                'rect': pygame.Rect(x, y, SHOP_CARD_W, SHOP_CARD_H),
                'cost': get_tower_cost(ttype),
            })
        return cards

    def set_speed(self, mult: float):
        self.speed_multiplier = mult
        self.paused = (mult == 0)

    def toggle_pause(self):
        if self.paused:
            self.paused = False
            self.speed_multiplier = 1.0
        else:
            self.paused = True
            self.speed_multiplier = 0.0

    def start_wave(self):
        if self.sim.wave_state is None and self.sim.wave_no < 15:
            self.sim.start_wave()
            self.message = f"Wave {self.sim.wave_no} started!"
            self.message_timer = 2.0

    def upgrade_selected(self):
        if self.selected_tower and self.sim.upgrade_tower(self.selected_tower.pos):
            self.message = f"Upgraded {self.selected_tower.ttype}!"
            self.message_timer = 1.5

    def sell_selected(self):
        if self.selected_tower and self.sim.sell_tower(self.selected_tower.pos):
            self.message = f"Sold {self.selected_tower.ttype} for {self.selected_tower.sell_value} coins"
            self.message_timer = 1.5
            self.selected_tower = None

    def handle_event(self, event: pygame.event.Event):
        # Speed buttons
        for btn in self.speed_buttons:
            btn.handle_event(event)

        # Start wave
        self.start_wave_btn.handle_event(event)

        # Upgrade/sell
        self.upgrade_btn.handle_event(event)
        self.sell_btn.handle_event(event)

        # Keyboard
        if event.type == pygame.KEYDOWN:
            if event.key == pygame.K_ESCAPE:
                self.manager.switch_screen('pause')
            elif event.key == pygame.K_SPACE:
                self.start_wave()
            elif event.key == pygame.K_f:
                self.set_speed(2.0 if self.speed_multiplier == 1.0 else 1.0)
            elif event.key in (pygame.K_1, pygame.K_2, pygame.K_3, pygame.K_4):
                idx = event.key - pygame.K_1
                if idx < len(TOWER_TYPE_LIST):
                    self.select_tower_type(TOWER_TYPE_LIST[idx])
            elif event.key == pygame.K_r:
                # Reset ghost
                self.selected_tower_type = None

        # Mouse
        if event.type == pygame.MOUSEMOTION:
            if is_in_grid(*event.pos):
                tx, ty = screen_to_tile(*event.pos)
                if (0 <= tx < GRID_W and 0 <= ty < GRID_H and
                    self.grid.is_open((tx, ty)) and
                    (tx, ty) not in self.path and
                    (tx, ty) != SPAWN_POS and (tx, ty) != BASE_POS and
                    not any(t.pos == (tx, ty) for t in self.sim.towers)):
                    self.ghost_pos = (tx, ty)
                else:
                    self.ghost_pos = None
            else:
                self.ghost_pos = None

        elif event.type == pygame.MOUSEBUTTONDOWN:
            if event.button == 1:  # Left click
                # Check shop cards first
                for card in self.shop_cards:
                    if card['rect'].collidepoint(event.pos):
                        self.select_tower_type(card['type'])
                        break
                else:
                    # Check grid click for placing tower
                    if self.ghost_pos and self.selected_tower_type:
                        if self.sim.place_tower(self.selected_tower_type, self.ghost_pos):
                            self.message = f"Built {self.selected_tower_type}!"
                            self.message_timer = 1.5
                            self.selected_tower_type = None
                        else:
                            self.message = "Cannot place tower there"
                            self.message_timer = 1.5

                    # Check tower selection
                    tx, ty = screen_to_tile(*event.pos)
                    tower = self._get_tower_at((tx, ty))
                    if tower:
                        self.selected_tower = tower
                    else:
                        self.selected_tower = None

            elif event.button == 3:  # Right click - cancel placement
                self.selected_tower_type = None
                self.ghost_pos = None

    def _get_tower_at(self, pos: Tuple[int, int]):
        for tower in self.sim.towers:
            if tower.pos == pos:
                return tower
        return None

    def select_tower_type(self, ttype: str):
        self.selected_tower_type = ttype
        self.selected_tower = None

    def __init__(self, screen_manager, grid: Grid = None, seed: int = 0, director: Callable = None):
        self.manager = screen_manager
        self.grid = grid or Grid()
        self.seed = seed

        # Load director if not provided
        if director is None:
            director = load_director()

        # Create simulation with director
        self.sim = create_simulation(self.grid, seed=seed, director=director)

        # UI State
        self.selected_tower_type: Optional[str] = None
        self.ghost_pos: Optional[Tuple[int, int]] = None
        self.selected_tower: Optional[object] = None  # Tower instance
        self.speed_multiplier = 1.0
        self.paused = False
        self.show_ranges = True
        self.message = ""
        self.message_timer = 0.0

        # Fixed timestep accumulator
        self._sim_accumulator = 0.0
        self._sim_fixed_dt = Simulation.FIXED_DT  # 1/30

        # Pre-compute path for drawing
        self.path = self.sim.path

        # Create UI buttons
        self._create_buttons()

        # Tower shop cards (vertical in right panel)
        self.shop_cards = self._create_shop_cards()

    def update(self, dt: float):
        # Update message timer
        if self.message_timer > 0:
            self.message_timer -= dt
            if self.message_timer <= 0:
                self.message = ""

        # Update simulation with fixed timestep
        if not self.paused and not self.sim.done:
            # Accumulate time with speed multiplier
            self._sim_accumulator += dt * self.speed_multiplier

            # Step simulation at fixed intervals
            while self._sim_accumulator >= self._sim_fixed_dt:
                self.sim.step(self._sim_fixed_dt)
                self._sim_accumulator -= self._sim_fixed_dt

            # Clamp accumulator to prevent spiral of death
            max_accumulator = self._sim_fixed_dt * 5
            if self._sim_accumulator > max_accumulator:
                self._sim_accumulator = max_accumulator

    def draw(self, surface: pygame.Surface):
        # Background
        surface.fill(Colors.BG_DARK)

        # Draw grid
        self._draw_grid(surface)

        # Draw path
        self._draw_path(surface)

        # Draw towers
        self._draw_towers(surface)

        # Draw enemies
        self._draw_enemies(surface)

        # Draw ghost tower
        if self.ghost_pos and self.selected_tower_type:
            self._draw_ghost_tower(surface)

        # Draw range circle for selected tower
        if self.selected_tower and self.show_ranges:
            self._draw_range_circle(surface)

        # Draw HUD
        self._draw_hud(surface)

        # Draw shop
        self._draw_shop(surface)

        # Draw tower panel
        self._draw_tower_panel(surface)

        # Draw message bar
        self._draw_message_bar(surface)

    def _draw_grid(self, surface: pygame.Surface):
        """Draw grid tiles."""
        for y in range(GRID_H):
            for x in range(GRID_W):
                pos = (x, y)
                rect = pygame.Rect(GRID_OFFSET_X + x * TILE_SIZE,
                                   GRID_OFFSET_Y + y * TILE_SIZE,
                                   TILE_SIZE, TILE_SIZE)

                # Determine tile color
                if pos == SPAWN_POS:
                    color = Colors.TILE_SPAWN
                elif pos == BASE_POS:
                    color = Colors.TILE_BASE
                elif pos in self.path:
                    color = Colors.TILE_PATH
                elif self.grid.is_blocked(pos):
                    color = Colors.TILE_BLOCKED
                elif self.grid.is_open(pos):
                    color = Colors.TILE_BUILDABLE
                else:
                    color = Colors.TILE_BLOCKED

                pygame.draw.rect(surface, color, rect)
                pygame.draw.rect(surface, Colors.BORDER, rect, 1)

    def _draw_path(self, surface: pygame.Surface):
        """Draw path connecting line."""
        if len(self.path) < 2:
            return

        points = [tile_to_screen(x, y) for x, y in self.path]
        pygame.draw.lines(surface, Colors.TEXT_ACCENT, False, points, 3)

    def _draw_towers(self, surface: pygame.Surface):
        """Draw all towers."""
        for tower in self.sim.towers:
            tx, ty = tower.pos
            center = tile_to_screen(tx, ty)
            color = self._get_tower_color(tower.ttype)

            # Tower body
            pygame.draw.circle(surface, color, center, TILE_SIZE // 2 - 4)
            pygame.draw.circle(surface, Colors.WHITE, center, TILE_SIZE // 2 - 4, 2)

            # Level indicator
            if tower.level > 1:
                level_text = FONT_SMALL.render(str(tower.level), True, Colors.WHITE)
                surface.blit(level_text, (center[0] - 4, center[1] - 8))

            # Selection highlight
            if tower is self.selected_tower:
                pygame.draw.circle(surface, Colors.TEXT_ACCENT, center, TILE_SIZE // 2 + 2, 3)

    def _get_tower_color(self, ttype: str) -> Tuple[int, int, int]:
        colors = {
            'archer': Colors.TOWER_ARCHER,
            'cannon': Colors.TOWER_CANNON,
            'mage': Colors.TOWER_MAGE,
            'slow': Colors.TOWER_SLOW,
        }
        return colors.get(ttype, Colors.WHITE)

    def _draw_enemies(self, surface: pygame.Surface):
        """Draw all enemies."""
        if not self.sim.wave_state:
            return

        for enemy in self.sim.wave_state.enemies:
            if not enemy.alive:
                continue

            ex, ey = enemy.pos
            screen_x = GRID_OFFSET_X + int(ex * TILE_SIZE) + TILE_SIZE // 2
            screen_y = GRID_OFFSET_Y + int(ey * TILE_SIZE) + TILE_SIZE // 2

            color = self._get_enemy_color(enemy.etype)
            radius = 8 if enemy.etype != 'boss' else 14

            # Enemy body
            pygame.draw.circle(surface, color, (screen_x, screen_y), radius)
            pygame.draw.circle(surface, Colors.WHITE, (screen_x, screen_y), radius, 1)

            # HP bar above enemy
            if enemy.hp < enemy.max_hp:
                bar_w = 24
                bar_h = 4
                bar_x = screen_x - bar_w // 2
                bar_y = screen_y - radius - 8
                pygame.draw.rect(surface, Colors.HP_RED, (bar_x, bar_y, bar_w, bar_h))
                hp_w = int(bar_w * enemy.hp / enemy.max_hp)
                pygame.draw.rect(surface, Colors.HP_GREEN, (bar_x, bar_y, hp_w, bar_h))

            # Slow indicator
            if enemy.slow_factor < 1.0:
                pygame.draw.circle(surface, Colors.TOWER_SLOW, (screen_x, screen_y), radius + 3, 2)

    def _get_enemy_color(self, etype: str) -> Tuple[int, int, int]:
        colors = {
            'basic': Colors.ENEMY_BASIC,
            'fast': Colors.ENEMY_FAST,
            'armoured': Colors.ENEMY_ARMOURED,
            'boss': Colors.ENEMY_BOSS,
        }
        return colors.get(etype, Colors.WHITE)

    def _draw_ghost_tower(self, surface: pygame.Surface):
        """Draw ghost tower at mouse position."""
        if not self.ghost_pos:
            return

        tx, ty = self.ghost_pos
        center = tile_to_screen(tx, ty)
        color = self._get_tower_color(self.selected_tower_type)

        # Semi-transparent ghost
        ghost_surf = pygame.Surface((TILE_SIZE, TILE_SIZE), pygame.SRCALPHA)
        pygame.draw.circle(ghost_surf, (*color, 128), (TILE_SIZE // 2, TILE_SIZE // 2), TILE_SIZE // 2 - 4)
        surface.blit(ghost_surf, (center[0] - TILE_SIZE // 2, center[1] - TILE_SIZE // 2))

        # Range indicator
        if self.show_ranges:
            td = TOWER_TYPES[self.selected_tower_type]
            range_px = int(td.range * TILE_SIZE)
            pygame.draw.circle(surface, (*Colors.TILE_RANGE[:3], 60), center, range_px, 2)

    def _draw_range_circle(self, surface: pygame.Surface):
        """Draw range circle for selected tower."""
        tx, ty = self.selected_tower.pos
        center = tile_to_screen(tx, ty)
        range_px = int(self.selected_tower.range * TILE_SIZE)
        pygame.draw.circle(surface, (*Colors.TILE_RANGE[:3], 80), center, range_px, 2)

    def _draw_hud(self, surface: pygame.Surface):
        """Draw HUD: HP, coins, wave, speed."""
        # HP Bar (in LEFT_PANEL)
        hp_ratio = max(0, self.sim.hp / 100)
        hp_color = Colors.HP_GREEN if hp_ratio > 0.5 else (Colors.HP_YELLOW if hp_ratio > 0.25 else Colors.HP_RED)
        pygame.draw.rect(surface, Colors.DARK_GREY, Rects.HP_BAR, border_radius=4)
        hp_fill = pygame.Rect(Rects.HP_BAR.x, Rects.HP_BAR.y,
                              int(Rects.HP_BAR.width * hp_ratio), Rects.HP_BAR.height)
        pygame.draw.rect(surface, hp_color, hp_fill, border_radius=4)
        pygame.draw.rect(surface, Colors.BORDER, Rects.HP_BAR, 2, border_radius=4)
        hp_text = FONT_SMALL.render(f"HP: {self.sim.hp}/100", True, Colors.WHITE)
        surface.blit(hp_text, (Rects.HP_BAR.x + 5, Rects.HP_BAR.y + 2))

        # Coins (in LEFT_PANEL)
        coin_text = FONT_MEDIUM.render(f"Coins: {self.sim.coins}", True, Colors.COIN_GOLD)
        surface.blit(coin_text, (Rects.COIN_DISPLAY.x, Rects.COIN_DISPLAY.y))

        # Wave (in TOP_BAR center)
        wave_text = FONT_LARGE.render(f"Wave {self.sim.wave_no} / 15", True, Colors.TEXT_ACCENT)
        wave_rect = wave_text.get_rect(center=Rects.WAVE_DISPLAY.center)
        surface.blit(wave_text, wave_rect)

        # Speed buttons (in TOP_BAR right)
        for btn in self.speed_buttons:
            # Highlight active speed
            if (btn.text == "1x" and self.speed_multiplier == 1.0 and not self.paused) or \
               (btn.text == "2x" and self.speed_multiplier == 2.0) or \
               (btn.text == "Pause" and self.paused):
                btn.hovered = True
            btn.draw(surface)

        # Start wave button (in BOTTOM_BAR, only if no wave active)
        if self.sim.wave_state is None and self.sim.wave_no < 15:
            self.start_wave_btn.draw(surface)

    def _draw_shop(self, surface: pygame.Surface):
        """Draw tower shop cards with clean vertical layout using computed constants."""
        for card in self.shop_cards:
            rect = card['rect']
            ttype = card['type']
            cost = card['cost']
            td = TOWER_TYPES[ttype]

            # Card background
            can_afford = self.sim.coins >= cost
            bg_color = Colors.BG_PANEL_HOVER if (self.selected_tower_type == ttype) else Colors.BG_PANEL
            if not can_afford:
                bg_color = Colors.DARK_GREY
            draw_panel(surface, rect, bg_color=bg_color)

            # Selection highlight border
            if self.selected_tower_type == ttype:
                pygame.draw.rect(surface, Colors.BORDER_FOCUS, rect, 3, border_radius=6)

            cx = rect.centerx
            pad_left = rect.x + 10
            pad_right = rect.right - 10
            usable_w = pad_right - pad_left

            # Layout from card top using computed constants
            y = rect.y + SHOP_CARD_PADDING_TOP

            # 1. Icon (colored circle)
            icon_r = SHOP_ICON_DIAMETER // 2
            icon_y = y + icon_r
            pygame.draw.circle(surface, self._get_tower_color(ttype), (cx, icon_y), icon_r)
            pygame.draw.circle(surface, Colors.WHITE, (cx, icon_y), icon_r, 2)
            y = icon_y + icon_r + SHOP_GAP_AFTER_ICON

            # 2. Tower name (bold/white)
            name_text = FONT_SMALL.render(td.name, True, Colors.TEXT_PRIMARY)
            name_rect = name_text.get_rect(centerx=cx, y=y)
            surface.blit(name_text, name_rect)
            y = name_rect.bottom + SHOP_GAP_AFTER_ICON

            # 3. Stats - split into two lines to fit narrow panel
            # Line 1: Range and Damage
            stats1 = f"R:{td.range}  D:{td.damage}"
            # Line 2: Attack speed
            stats2 = f"Spd:{td.rate}/s" if td.rate > 0 else "Slow tower"
            stats_color = Colors.TEXT_SECONDARY

            stats1_text = FONT_SMALL.render(stats1, True, stats_color)
            stats1_rect = stats1_text.get_rect(centerx=cx, y=y)
            if stats1_rect.width > usable_w:
                # Text too wide - reduce font or truncate (unlikely with split stats)
                pass
            surface.blit(stats1_text, stats1_rect)
            y = stats1_rect.bottom + 4  # 4px gap between stat lines

            stats2_text = FONT_SMALL.render(stats2, True, stats_color)
            stats2_rect = stats2_text.get_rect(centerx=cx, y=y)
            if stats2_rect.width > usable_w:
                pass
            surface.blit(stats2_text, stats2_rect)
            y = stats2_rect.bottom + SHOP_GAP_BETWEEN_STATS_AND_COST

            # 4. Cost (yellow)
            cost_color = Colors.COIN_GOLD if can_afford else Colors.TEXT_DISABLED
            cost_text = FONT_SMALL.render(f"{cost} coins", True, cost_color)
            cost_rect = cost_text.get_rect(centerx=cx, y=y)
            surface.blit(cost_text, cost_rect)

            # Verify cost fits within card (with bottom padding)
            # cost_rect.bottom should be <= rect.bottom - SHOP_CARD_PADDING_BOTTOM

    def _draw_tower_panel(self, surface: pygame.Surface):
        """Draw selected tower info panel (in RIGHT_PANEL below shop)."""
        if not self.selected_tower:
            return

        tower = self.selected_tower
        td = TOWER_TYPES[tower.ttype]

        # Panel background
        draw_panel(surface, Rects.TOWER_PANEL)

        y = Rects.TOWER_PANEL.y + 10
        x = Rects.TOWER_PANEL.x + 8
        w = Rects.TOWER_PANEL.width - 16

        # Tower name and level (smaller font to fit)
        title = FONT_MEDIUM.render(f"{td.name} Lv.{tower.level}", True, Colors.TEXT_ACCENT)
        surface.blit(title, (x, y))
        y += 28

        # Stats (compact)
        stats = [
            f"Rng: {tower.range:.1f}",
            f"Dmg: {tower.damage:.0f}",
            f"Rate: {tower.rate:.1f}/s",
            f"Eff: {td.effect[:4]}",
        ]
        if td.effect == 'area':
            stats.append(f"Rad: {td.area_radius}")
        elif td.effect == 'slow':
            stats.append(f"Slow: {(1-td.slow_factor)*100:.0f}%")

        for stat in stats:
            stat_text = FONT_SMALL.render(stat, True, Colors.TEXT_PRIMARY)
            surface.blit(stat_text, (x, y))
            y += 20

        # Upgrade/Sell buttons (positioned relative to panel)
        self.upgrade_btn.enabled = tower.can_upgrade() and self.sim.coins >= tower.upgrade_cost
        upgrade_text = f"Upg ({tower.upgrade_cost})" if tower.can_upgrade() else "Max"
        self.upgrade_btn.text = upgrade_text
        self.upgrade_btn.rect.y = Rects.TOWER_PANEL.y + Rects.TOWER_PANEL.height - 80
        self.upgrade_btn.draw(surface)

        self.sell_btn.text = f"Sell ({tower.sell_value})"
        self.sell_btn.rect.y = Rects.TOWER_PANEL.y + Rects.TOWER_PANEL.height - 80
        self.sell_btn.draw(surface)

    def _draw_message_bar(self, surface: pygame.Surface):
        """Draw message bar at bottom (in BOTTOM_BAR)."""
        if self.message:
            draw_panel(surface, Rects.MESSAGE_BAR, bg_color=Colors.BG_PANEL)
            msg_text = FONT_MEDIUM.render(self.message, True, Colors.TEXT_ACCENT)
            msg_rect = msg_text.get_rect(center=Rects.MESSAGE_BAR.center)
            surface.blit(msg_text, msg_rect)

        # Controls hint (below message bar in BOTTOM_BAR)
        hint = "1-4: Tower | Space: Wave | F: 2x | ESC: Pause | R: Cancel"
        hint_text = FONT_SMALL.render(hint, True, Colors.TEXT_DISABLED)
        hint_rect = hint_text.get_rect(centerx=SCREEN_W // 2, y=Rects.BOTTOM_BAR.bottom - 12)
        surface.blit(hint_text, hint_rect)