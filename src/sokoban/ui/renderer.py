import pygame
from .assets import ASSETS
from .character import player_sprites

MAX_TILE = 72
MIN_TILE = 24
SRC_CELL = 16
TOP = 66
BOTTOM = 80
MARGIN = 18
TILESET_PATH = str(ASSETS / "tileset.png")

COLORS = {
    "bg": (22, 22, 22), 
    "text": (240, 243, 247),
    "muted": (172, 184, 200), 
    "red": (229, 94, 94), 
    "goal": (73, 184, 132),
}

TILE_COORDS = {
    "wall": (3, 0),
    "floor": (1, 0),
    "goal": (0, 3),
    "crate": (4, 1),
    "crate_goal": (4, 2),
}

_TEXTURES = {}


def load_textures(size):
    
    if _TEXTURES and _TEXTURES["floor"].get_width() == size:
        return _TEXTURES

    sheet = pygame.image.load(TILESET_PATH).convert_alpha()
    
    for name, (row, col) in TILE_COORDS.items():
    
        rect = pygame.Rect(col * SRC_CELL, row * SRC_CELL, SRC_CELL, SRC_CELL)
        tile = sheet.subsurface(rect).copy()
        _TEXTURES[name] = pygame.transform.scale(tile, (size, size))

    _TEXTURES.update(player_sprites(size))
    
    return _TEXTURES


def window_size(levels, desktop):
    
    width = max(level.width for level in levels) * MAX_TILE + 2 * MARGIN
    height = max(level.height for level in levels) * MAX_TILE + TOP + BOTTOM
    
    return min(max(480, width), int(desktop[0] * .9)), min(height, int(desktop[1] * .88))


def viewport(env, window, overview=False):
    
    width = max(1, window[0] - 2 * MARGIN)
    height = max(1, window[1] - TOP - BOTTOM)
    
    fit = min(width // env.width, height // env.height, MAX_TILE)
    size = min(width, height, max(1 if overview else MIN_TILE, fit))
    cols = min(env.width, width // size)
    rows = min(env.height, height // size)
    
    r, c = env.player
    
    top = min(max(0, r - rows // 2), env.height - rows)
    left = min(max(0, c - cols // 2), env.width - cols)
    
    return size, pygame.Rect(left, top, cols, rows)


def draw_overview(screen, env):
    """
    Keep the entire board visible even when a tile is smaller than one pixel.
    """

    width = max(1, screen.get_width() - 2 * MARGIN)
    height = max(1, screen.get_height() - TOP - BOTTOM)
    scale = min(width / env.width, height / env.height)
    
    board = pygame.Rect(0, 0, max(1, int(env.width * scale)), max(1, int(env.height * scale)))
    board.center = (screen.get_width() // 2, TOP + height // 2)
    screen.fill("#608b36", board)
    
    for cells, color, minimum in [(env.walls, "#236389", 1), (env.goals, "#ff9452", 3),
                                  (env.boxes, "#803522", 3), ([env.player], "#ffeb74", 5)]:
    
        side = max(minimum, round(scale))
    
        for r, c in cells:
    
            mark = pygame.Rect(0, 0, side, side)
            mark.center = (board.x + int((c + .5) * scale), board.y + int((r + .5) * scale))
            screen.fill(color, mark)


def draw(screen, font, small_font, env, mode, status, facing="down", overview=False):
    
    size, view = viewport(env, screen.get_size(), overview)
    screen.fill(COLORS["bg"])

    mode_text = small_font.render(
        f"Mode: {mode.upper()}   -   Level: {env.level_name}   -   Moves: {env.steps}",
        True, COLORS["muted"]
    )
    
    screen.blit(mode_text, (MARGIN, 12))
    caption = f"{env.width} x {env.height} tiles"
    
    if overview or view.width < env.width or view.height < env.height:
        caption += "    -    Tab - Player view" if overview else "    -    Tab - Overview"
        
    screen.blit(small_font.render(caption, True, COLORS["text"]), (MARGIN, 34))

    if overview and size < 5:
        draw_overview(screen, env)
    else:
        draw_tiles(screen, env, facing, size, view)

    footer_y = screen.get_height() - BOTTOM + 14
    if status:
        color = COLORS["goal"] if env.is_solved() else COLORS["muted"]
        label = font if font.size(status)[0] <= screen.get_width() - 2 * MARGIN else small_font
        screen.blit(label.render(status, True, color), (MARGIN, footer_y))

    pygame.display.flip()


def draw_tiles(screen, env, facing, size, view):
    
    tex = load_textures(size)
    x0 = (screen.get_width() - view.width * size) // 2
    y0 = TOP + (screen.get_height() - TOP - BOTTOM - view.height * size) // 2
    
    for r in range(view.top, view.bottom):
        for c in range(view.left, view.right):
            
            pos = (x0 + (c - view.left) * size, y0 + (r - view.top) * size)
            screen.blit(tex["wall"] if (r, c) in env.walls else tex["floor"], pos)

            if (r, c) in env.goals and (r, c) not in env.boxes:
                screen.blit(tex["goal"], pos)

            if (r, c) in env.boxes:
                screen.blit(tex["crate_goal"] if (r, c) in env.goals else tex["crate"], pos)

            if (r, c) == env.player:
                screen.blit(tex[facing], pos)
