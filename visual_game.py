import os
import pygame
import sys

from game import Game2048Env, to_value
from heuristic_agent import choose_action
from logger import log_game


UP = 0
RIGHT = 1
DOWN = 2
LEFT = 3


WINDOW_SIZE = 500
GRID_SIZE = 4
TILE_SIZE = WINDOW_SIZE // GRID_SIZE
FPS = 60
BOT_MOVE_DELAY_MS = 150
OUTPUT_DIR = "outputs"


TILE_COLORS = {
    0: (205, 193, 180),
    2: (238, 228, 218),
    4: (237, 224, 200),
    8: (242, 177, 121),
    16: (245, 149, 99),
    32: (246, 124, 95),
    64: (246, 94, 59),
    128: (237, 207, 114),
    256: (237, 204, 97),
    512: (237, 200, 80),
    1024: (237, 197, 63),
    2048: (237, 194, 46),

    #troll
    4096: (60, 180, 75),
    8192: (0, 130, 200),
    16384: (145, 30, 180),
    32768: (230, 25, 75),
    65536: (240, 50, 230),
    131072: (255, 140, 0),
    262144: (128, 0, 0),
}


def draw_board(screen, env, font, small_font, bot_mode):
    screen.fill((187, 173, 160))

    board = env.board

    for r in range(GRID_SIZE):
        for c in range(GRID_SIZE):
            value = to_value(board[r, c])
            color = TILE_COLORS.get(value, (60, 58, 50))

            x = c * TILE_SIZE
            y = r * TILE_SIZE

            rect = pygame.Rect(x + 6, y + 6, TILE_SIZE - 12, TILE_SIZE - 12)
            pygame.draw.rect(screen, color, rect, border_radius=10)

            if value != 0:
                text_color = (119, 110, 101) if value <= 4 else (249, 246, 242)
                text = font.render(str(value), True, text_color)
                text_rect = text.get_rect(center=rect.center)
                screen.blit(text, text_rect)

    status = f"Score: {env.score} | Mode: {'BOT' if bot_mode else 'HUMAN'} | B toggle | R reset"
    status_text = small_font.render(status, True, (255, 255, 255))
    screen.blit(status_text, (10, WINDOW_SIZE - 24))


def handle_human_key(event, env):
    key_to_action = {
        pygame.K_UP: UP,
        pygame.K_w: UP,
        pygame.K_RIGHT: RIGHT,
        pygame.K_d: RIGHT,
        pygame.K_DOWN: DOWN,
        pygame.K_s: DOWN,
        pygame.K_LEFT: LEFT,
        pygame.K_a: LEFT,
    }

    if event.key in key_to_action:
        env.step(key_to_action[event.key])


def main():
    pygame.init()

    screen = pygame.display.set_mode((WINDOW_SIZE, WINDOW_SIZE))
    pygame.display.set_caption("2048 RL Interface")

    font = pygame.font.SysFont("arial", 42, bold=True)
    small_font = pygame.font.SysFont("arial", 18)

    clock = pygame.time.Clock()

    env = Game2048Env()
    env.reset()

    bot_mode = False
    last_bot_move_time = 0
    game_logged = False
    game_start_time = pygame.time.get_ticks()

    running = True

    while running:
        current_time = pygame.time.get_ticks()

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False

            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False

                elif event.key == pygame.K_r:
                    env.reset()
                    game_logged = False
                    game_start_time = current_time

                elif event.key == pygame.K_b:
                    bot_mode = not bot_mode

                elif not bot_mode:
                    handle_human_key(event, env)

        if bot_mode and not env.is_game_over():
            if current_time - last_bot_move_time >= BOT_MOVE_DELAY_MS:
                action = choose_action(env)

                if action is not None:
                    env.step(action)

                last_bot_move_time = current_time

        draw_board(screen, env, font, small_font, bot_mode)

        if env.is_game_over():
            game_over_text = font.render("GAME OVER", True, (255, 255, 255))
            rect = game_over_text.get_rect(center=(WINDOW_SIZE // 2, WINDOW_SIZE // 2))
            screen.blit(game_over_text, rect)

            if not game_logged:
                agent = "heuristic" if bot_mode else "human"
                log_path = os.path.join(OUTPUT_DIR, f"{agent}_games.csv")
                elapsed = (current_time - game_start_time) / 1000
                log_game(log_path, agent, env.score, to_value(env.board.max()), env.steps, elapsed)
                game_logged = True

        pygame.display.flip()
        clock.tick(FPS)

    pygame.quit()
    sys.exit()


if __name__ == "__main__":
    main()
