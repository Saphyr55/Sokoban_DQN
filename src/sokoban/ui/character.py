import pygame

from .assets import ASSETS

PLAYER_SHEET = ASSETS / "characters" / "main-character-4.png"
IDLE_FRAMES = {"down": (0, 0), "up": (3, 0), "right": (2, 1), "left": (0, 2)}


def player_sprites(size):
    
    sheet = pygame.image.load(str(PLAYER_SHEET))
    
    return {
        direction: pygame.transform.scale(
            sheet.subsurface((col * 16, row * 16, 16, 16)), (size, size)
        )
        for direction, (col, row) in IDLE_FRAMES.items()
    }
