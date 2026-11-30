"""
Layout constants, colors, and UI primitives for Pygame GUI.
All rectangles, colors, and widget definitions in one place.
Target: 1280x720, 48px tiles.
"""

import pygame
from typing import Tuple, List, Optional
from dataclasses import dataclass


# Screen
SCREEN_W = 1280
SCREEN_H = 720
FPS = 60

# Grid
TILE_SIZE = 48
GRID_W = 20
GRID_H = 12
GRID_PIXEL_W = GRID_W * TILE_SIZE  # 960
GRID_PIXEL_H = GRID_H * TILE_SIZE  # 576
GRID_OFFSET_X = (SCREEN_W - GRID_PIXEL_W) // 2  # 160
GRID_OFFSET_Y = (SCREEN_H - GRID_PIXEL_H) // 2  # 72

# Derived layout constants
LEFT_MARGIN = GRID_OFFSET_X  # 160
RIGHT_MARGIN_START = GRID_OFFSET_X + GRID_PIXEL_W + 10  # 1130
RIGHT_MARGIN_W = SCREEN_W - RIGHT_MARGIN_START - 10  # 140
TOP_MARGIN_H = GRID_OFFSET_Y  # 72
BOTTOM_MARGIN_Y = GRID_OFFSET_Y + GRID_PIXEL_H + 10  # 658
BOTTOM_MARGIN_H = SCREEN_H - BOTTOM_MARGIN_Y - 10  # 52

# Colors (RGB)
class Colors:
    # Base
    BLACK = (0, 0, 0)
    WHITE = (255, 255, 255)
    GREY = (128, 128, 128)
    DARK_GREY = (64, 64, 64)
    LIGHT_GREY = (192, 192, 192)

    # UI
    BG_DARK = (30, 30, 40)
    BG_PANEL = (45, 45, 60)
    BG_PANEL_HOVER = (60, 60, 80)
    BORDER = (100, 100, 120)
    BORDER_FOCUS = (100, 200, 255)

    # Text
    TEXT_PRIMARY = (240, 240, 240)
    TEXT_SECONDARY = (180, 180, 180)
    TEXT_DISABLED = (100, 100, 100)
    TEXT_ACCENT = (100, 255, 200)

    # Game
    TILE_OPEN = (50, 50, 70)
    TILE_BLOCKED = (80, 40, 40)
    TILE_PATH = (60, 80, 60)
    TILE_SPAWN = (100, 255, 100)
    TILE_BASE = (255, 100, 100)
    TILE_BUILDABLE = (70, 70, 90)
    TILE_HOVER = (100, 150, 255)
    TILE_RANGE = (100, 200, 255, 60)
    TILE_INVALID = (255, 100, 100, 100)

    # Towers
    TOWER_ARCHER = (100, 255, 150)
    TOWER_CANNON = (255, 150, 50)
    TOWER_MAGE = (150, 100, 255)
    TOWER_SLOW = (100, 200, 255)

    # Enemies
    ENEMY_BASIC = (200, 200, 200)
    ENEMY_FAST = (255, 255, 100)
    ENEMY_ARMOURED = (180, 180, 80)
    ENEMY_BOSS = (255, 50, 50)

    # HP/Resources
    HP_GREEN = (80, 255, 80)
    HP_YELLOW = (255, 255, 80)
    HP_RED = (255, 80, 80)
    COIN_GOLD = (255, 215, 0)

    # Status
    MODEL_GREEN = (80, 255, 80)
    MODEL_AMBER = (255, 200, 50)
    MODEL_RED = (255, 80, 80)

    # Color-blind palette (with shapes)
    CB_BLUE = (0, 114, 178)
    CB_ORANGE = (230, 159, 0)
    CB_GREEN = (0, 158, 115)
    CB_RED = (213, 94, 0)
    CB_PURPLE = (204, 121, 167)
    CB_BROWN = (148, 103, 189)
    CB_PINK = (240, 228, 66)
    CB_GREY = (86, 86, 86)


# Fonts
def get_font(size: int, bold: bool = False) -> pygame.font.Font:
    """Get pygame font (uses system default)."""
    return pygame.font.SysFont('arial', size, bold=bold)


# Initialize pygame font module and fonts at module level
pygame.font.init()
FONT_SMALL = get_font(14)
FONT_MEDIUM = get_font(18)
FONT_LARGE = get_font(24)
FONT_TITLE = get_font(36, bold=True)


def init_fonts():
    """Re-initialize fonts and compute shop card layout from font metrics."""
    global FONT_SMALL, FONT_MEDIUM, FONT_LARGE, FONT_TITLE
    global SHOP_NAME_HEIGHT, SHOP_STATS_LINE_HEIGHT, SHOP_COST_HEIGHT, SHOP_CARD_H
    FONT_SMALL = get_font(14)
    FONT_MEDIUM = get_font(18)
    FONT_LARGE = get_font(24)
    FONT_TITLE = get_font(36, bold=True)

    # Compute shop card layout from actual font heights
    SHOP_NAME_HEIGHT = FONT_SMALL.get_height()
    SHOP_STATS_LINE_HEIGHT = FONT_SMALL.get_height()
    SHOP_COST_HEIGHT = FONT_SMALL.get_height()

    # CARD_HEIGHT = padding_top + icon_diameter + gap_after_icon + name_height
    #              + 2 * stats_line_height + gap_between_stats_cost + cost_height + padding_bottom
    SHOP_CARD_H = (SHOP_CARD_PADDING_TOP + SHOP_ICON_DIAMETER + SHOP_GAP_AFTER_ICON
                   + SHOP_NAME_HEIGHT + 2 * SHOP_STATS_LINE_HEIGHT
                   + SHOP_GAP_BETWEEN_STATS_AND_COST + SHOP_COST_HEIGHT
                   + SHOP_CARD_PADDING_BOTTOM)

    # Ensure minimum card height
    SHOP_CARD_H = max(SHOP_CARD_H, 130)

    # Update Rects class attributes that depend on SHOP_CARD_H
    Rects.TOWER_PANEL_START_Y = GRID_OFFSET_Y + 10 + 4 * (SHOP_CARD_H + SHOP_CARD_GAP) + 10
    Rects.TOWER_PANEL = pygame.Rect(Rects.TOWER_PANEL_X, Rects.TOWER_PANEL_START_Y,
                                     Rects.TOWER_PANEL_W,
                                     GRID_PIXEL_H - (Rects.TOWER_PANEL_START_Y - GRID_OFFSET_Y))


# Shop (vertical in RIGHT_PANEL) - layout constants computed from fonts
SHOP_CARD_W = RIGHT_MARGIN_W - 10  # 130
SHOP_START_X = RIGHT_MARGIN_START + 5
SHOP_START_Y = GRID_OFFSET_Y + 10

# Layout constants (will be initialized after fonts are ready)
SHOP_CARD_PADDING_TOP = 8
SHOP_CARD_PADDING_BOTTOM = 8
SHOP_ICON_DIAMETER = 32
SHOP_GAP_AFTER_ICON = 6
SHOP_GAP_BETWEEN_STATS_AND_COST = 6
SHOP_CARD_GAP = 8

# These will be set in init_fonts() after font metrics are available
SHOP_NAME_HEIGHT = 0
SHOP_STATS_LINE_HEIGHT = 0
SHOP_COST_HEIGHT = 0
SHOP_CARD_H = 130  # default minimum, updated by init_fonts()


# Rectangles (pre-computed) - NON-OVERLAPPING layout
class Rects:
    # Main areas - no overlap with grid
    GRID_RECT = pygame.Rect(GRID_OFFSET_X, GRID_OFFSET_Y, GRID_PIXEL_W, GRID_PIXEL_H)
    LEFT_PANEL = pygame.Rect(10, GRID_OFFSET_Y, LEFT_MARGIN - 20, GRID_PIXEL_H)
    RIGHT_PANEL = pygame.Rect(RIGHT_MARGIN_START, GRID_OFFSET_Y, RIGHT_MARGIN_W, GRID_PIXEL_H)
    TOP_BAR = pygame.Rect(GRID_OFFSET_X, 10, GRID_PIXEL_W, TOP_MARGIN_H - 10)
    BOTTOM_BAR = pygame.Rect(GRID_OFFSET_X, BOTTOM_MARGIN_Y, GRID_PIXEL_W, BOTTOM_MARGIN_H)

    # HUD elements in TOP_BAR
    HP_BAR = pygame.Rect(10, GRID_OFFSET_Y + 10, 130, 25)
    COIN_DISPLAY = pygame.Rect(10, GRID_OFFSET_Y + 40, 130, 25)
    WAVE_DISPLAY = pygame.Rect(GRID_OFFSET_X + GRID_PIXEL_W // 2 - 100, 15, 200, 30)
    SPEED_BUTTONS = pygame.Rect(RIGHT_MARGIN_START, 15, RIGHT_MARGIN_W, 30)

    # Tower panel (below shop in RIGHT_PANEL)
    TOWER_PANEL_X = RIGHT_MARGIN_START + 5
    TOWER_PANEL_W = RIGHT_MARGIN_W - 10  # 130
    TOWER_PANEL_START_Y = GRID_OFFSET_Y + 10 + 4 * (SHOP_CARD_H + SHOP_CARD_GAP) + 10  # below 4 shop cards

    # Message bar in BOTTOM_BAR
    MESSAGE_BAR = pygame.Rect(GRID_OFFSET_X + 10, BOTTOM_MARGIN_Y + 5, GRID_PIXEL_W - 20, 30)

    # Start wave button in BOTTOM_BAR
    START_WAVE_BTN = pygame.Rect(SCREEN_W // 2 - 100, BOTTOM_MARGIN_Y + 5, 200, 40)

    # Tower panel (below shop in RIGHT_PANEL)
    TOWER_PANEL = pygame.Rect(TOWER_PANEL_X, TOWER_PANEL_START_Y, TOWER_PANEL_W, GRID_PIXEL_H - (TOWER_PANEL_START_Y - GRID_OFFSET_Y))


# Widgets
@dataclass
class Button:
    rect: pygame.Rect
    text: str
    callback: callable = None
    enabled: bool = True
    hovered: bool = False
    font: pygame.font.Font = None

    def __post_init__(self):
        if self.font is None:
            self.font = FONT_MEDIUM

    def draw(self, surface: pygame.Surface):
        color = Colors.BG_PANEL_HOVER if self.hovered and self.enabled else Colors.BG_PANEL
        if not self.enabled:
            color = Colors.DARK_GREY

        pygame.draw.rect(surface, color, self.rect, border_radius=6)
        pygame.draw.rect(surface, Colors.BORDER_FOCUS if self.hovered else Colors.BORDER,
                         self.rect, 2, border_radius=6)

        text_color = Colors.TEXT_PRIMARY if self.enabled else Colors.TEXT_DISABLED
        text_surf = self.font.render(self.text, True, text_color)
        text_rect = text_surf.get_rect(center=self.rect.center)
        surface.blit(text_surf, text_rect)

    def handle_event(self, event: pygame.event.Event) -> bool:
        if not self.enabled:
            return False

        if event.type == pygame.MOUSEMOTION:
            self.hovered = self.rect.collidepoint(event.pos)
        elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            if self.rect.collidepoint(event.pos) and self.callback:
                self.callback()
                return True
        return False


@dataclass
class Slider:
    rect: pygame.Rect
    min_val: float
    max_val: float
    value: float
    label: str = ""
    callback: callable = None
    dragging: bool = False

    @property
    def normalized(self) -> float:
        return (self.value - self.min_val) / (self.max_val - self.min_val)

    def draw(self, surface: pygame.Surface):
        # Track
        track_rect = pygame.Rect(self.rect.x, self.rect.centery - 4, self.rect.width, 8)
        pygame.draw.rect(surface, Colors.DARK_GREY, track_rect, border_radius=4)

        # Fill
        fill_w = int(track_rect.width * self.normalized)
        fill_rect = pygame.Rect(track_rect.x, track_rect.y, fill_w, track_rect.height)
        pygame.draw.rect(surface, Colors.TEXT_ACCENT, fill_rect, border_radius=4)

        # Handle
        handle_x = track_rect.x + fill_w
        handle_rect = pygame.Rect(handle_x - 8, track_rect.centery - 10, 16, 20)
        pygame.draw.rect(surface, Colors.WHITE, handle_rect, border_radius=4)
        pygame.draw.rect(surface, Colors.BORDER, handle_rect, 2, border_radius=4)

        # Label
        if self.label:
            label_surf = FONT_SMALL.render(f"{self.label}: {self.value:.1f}", True, Colors.TEXT_PRIMARY)
            surface.blit(label_surf, (self.rect.x, self.rect.y - 20))

    def handle_event(self, event: pygame.event.Event) -> bool:
        if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            if self.rect.collidepoint(event.pos):
                self.dragging = True
                self._update_from_mouse(event.pos)
                return True
        elif event.type == pygame.MOUSEBUTTONUP and event.button == 1:
            if self.dragging:
                self.dragging = False
                if self.callback:
                    self.callback(self.value)
                return True
        elif event.type == pygame.MOUSEMOTION and self.dragging:
            self._update_from_mouse(event.pos)
            return True
        return False

    def _update_from_mouse(self, pos: Tuple[int, int]):
        rel_x = max(0, min(1, (pos[0] - self.rect.x) / self.rect.width))
        self.value = self.min_val + rel_x * (self.max_val - self.min_val)


@dataclass
class Checkbox:
    rect: pygame.Rect
    label: str
    checked: bool = False
    callback: callable = None

    def draw(self, surface: pygame.Surface):
        # Box
        pygame.draw.rect(surface, Colors.BG_PANEL, self.rect, border_radius=4)
        pygame.draw.rect(surface, Colors.BORDER, self.rect, 2, border_radius=4)

        if self.checked:
            # Checkmark
            inner = self.rect.inflate(-6, -6)
            pygame.draw.rect(surface, Colors.TEXT_ACCENT, inner, border_radius=2)

        # Label
        label_surf = FONT_SMALL.render(self.label, True, Colors.TEXT_PRIMARY)
        surface.blit(label_surf, (self.rect.right + 8, self.rect.y))

    def handle_event(self, event: pygame.event.Event) -> bool:
        if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            if self.rect.collidepoint(event.pos):
                self.checked = not self.checked
                if self.callback:
                    self.callback(self.checked)
                return True
        return False


@dataclass
class StarRating:
    rect: pygame.Rect
    rating: int = 0  # 0-5
    max_stars: int = 5
    callback: callable = None
    hovered_star: int = -1

    def draw(self, surface: pygame.Surface):
        star_size = self.rect.height
        gap = 4

        for i in range(self.max_stars):
            x = self.rect.x + i * (star_size + gap)
            y = self.rect.y
            star_rect = pygame.Rect(x, y, star_size, star_size)

            filled = i < self.rating or i < self.hovered_star
            color = Colors.COIN_GOLD if filled else Colors.DARK_GREY
            border_color = Colors.COIN_GOLD if filled else Colors.BORDER

            # Draw star (simplified as polygon)
            points = self._star_points(star_rect.center, star_size // 2)
            pygame.draw.polygon(surface, color, points)
            pygame.draw.polygon(surface, border_color, points, 2)

    def _star_points(self, center: Tuple[int, int], radius: int) -> List[Tuple[int, int]]:
        cx, cy = center
        points = []
        for i in range(10):
            angle = i * 36 - 90  # Start at top
            r = radius if i % 2 == 0 else radius // 2
            x = cx + int(r * pygame.math.Vector2(1, 0).rotate(angle).x)
            y = cy + int(r * pygame.math.Vector2(1, 0).rotate(angle).y)
            points.append((x, y))
        return points

    def handle_event(self, event: pygame.event.Event) -> bool:
        if event.type == pygame.MOUSEMOTION:
            star_size = self.rect.height
            gap = 4
            for i in range(self.max_stars):
                x = self.rect.x + i * (star_size + gap)
                star_rect = pygame.Rect(x, self.rect.y, star_size, star_size)
                if star_rect.collidepoint(event.pos):
                    self.hovered_star = i + 1
                    break
            else:
                self.hovered_star = -1

        elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            if self.hovered_star > 0:
                self.rating = self.hovered_star
                if self.callback:
                    self.callback(self.rating)
                return True
        return False


@dataclass
class ProgressBar:
    rect: pygame.Rect
    value: float = 0.0  # 0.0 to 1.0
    label: str = ""
    color: Tuple[int, int, int] = Colors.TEXT_ACCENT

    def draw(self, surface: pygame.Surface):
        # Background
        pygame.draw.rect(surface, Colors.DARK_GREY, self.rect, border_radius=4)

        # Fill
        fill_w = int(self.rect.width * max(0, min(1, self.value)))
        if fill_w > 0:
            fill_rect = pygame.Rect(self.rect.x, self.rect.y, fill_w, self.rect.height)
            pygame.draw.rect(surface, self.color, fill_rect, border_radius=4)

        # Border
        pygame.draw.rect(surface, Colors.BORDER, self.rect, 2, border_radius=4)

        # Label
        if self.label:
            label_surf = FONT_SMALL.render(f"{self.label}: {int(self.value * 100)}%", True, Colors.TEXT_PRIMARY)
            label_rect = label_surf.get_rect(center=self.rect.center)
            surface.blit(label_surf, label_rect)


def draw_text(surface: pygame.Surface, text: str, pos: Tuple[int, int],
              font: pygame.font.Font = None, color: Tuple[int, int, int] = Colors.TEXT_PRIMARY,
              center: bool = False) -> pygame.Rect:
    """Draw text and return its rect."""
    if font is None:
        font = FONT_MEDIUM
    text_surf = font.render(text, True, color)
    text_rect = text_surf.get_rect()
    if center:
        text_rect.center = pos
    else:
        text_rect.topleft = pos
    surface.blit(text_surf, text_rect)
    return text_rect


def draw_panel(surface: pygame.Surface, rect: pygame.Rect,
               border_color: Tuple[int, int, int] = Colors.BORDER,
               bg_color: Tuple[int, int, int] = Colors.BG_PANEL,
               radius: int = 8):
    """Draw a panel with border."""
    pygame.draw.rect(surface, bg_color, rect, border_radius=radius)
    pygame.draw.rect(surface, border_color, rect, 2, border_radius=radius)


def tile_to_screen(tx: int, ty: int) -> Tuple[int, int]:
    """Convert grid tile coordinates to screen pixel coordinates (center of tile)."""
    return (GRID_OFFSET_X + tx * TILE_SIZE + TILE_SIZE // 2,
            GRID_OFFSET_Y + ty * TILE_SIZE + TILE_SIZE // 2)


def screen_to_tile(sx: int, sy: int) -> Tuple[int, int]:
    """Convert screen pixel coordinates to grid tile coordinates."""
    tx = (sx - GRID_OFFSET_X) // TILE_SIZE
    ty = (sy - GRID_OFFSET_Y) // TILE_SIZE
    return (tx, ty)


def is_in_grid(sx: int, sy: int) -> bool:
    """Check if screen coordinates are within grid area."""
    return Rects.GRID_RECT.collidepoint(sx, sy)