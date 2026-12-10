import random
import argparse

from typing import List, Tuple
from enum import IntEnum

import numpy as np
import pygame


class Agent(IntEnum):
    NONE = 0
    RED = 1
    BLUE = 2


def make_board(rows: int, cols: int):
    cells = rows * cols
    total_agents = int(cells * 0.45)
    empty_cells_count = cells - 2 * total_agents

    agents = (
        [Agent.NONE] * empty_cells_count
        + [Agent.RED] * total_agents
        + [Agent.BLUE] * total_agents
    )
    random.shuffle(agents)

    board = [agents[i * cols: (i + 1) * cols] for i in range(rows)]
    empty_cells = [
        (r, c)
        for r in range(rows)
        for c in range(cols)
        if board[r][c] == Agent.NONE
    ]
    return board, empty_cells


def get_random_agent(board: List[List[Agent]]):
    while True:
        random_row = random.randint(0, len(board) - 1)
        random_col = random.randint(0, len(board[0]) - 1)

        agent = board[random_row][random_col]

        if agent == Agent.NONE:
            continue

        return agent, (random_row, random_col)


def get_agent_neighbors(board: List[List[Agent]], agent_position: Tuple[int, int]):
    row, col = agent_position
    rows, cols = len(board), len(board[0])
    neighbors = []

    for dr in (-1, 0, 1):
        for dc in (-1, 0, 1):
            if dr == 0 and dc == 0:
                continue
            nr, nc = row + dr, col + dc
            if 0 <= nr < rows and 0 <= nc < cols:
                neighbors.append(board[nr][nc])

    return neighbors


def is_happy(agent: Agent, neighbors: List[Agent]):
    equal_neighbors = 0
    equal_neighbors_min_limit = 4

    for neighbor in neighbors:
        if neighbor == agent:
            equal_neighbors += 1

        if equal_neighbors >= equal_neighbors_min_limit:
            return True

    return False


def iteration(board: List[List[Agent]], empty_cells: List[Tuple[int, int]]):
    agent, (r, c) = get_random_agent(board)
    neighbors = get_agent_neighbors(board, (r, c))

    if not is_happy(agent, neighbors):
        empty_idx = random.randrange(len(empty_cells))
        er, ec = empty_cells[empty_idx]
        board[r][c], board[er][ec] = board[er][ec], board[r][c]
        empty_cells[empty_idx] = (r, c)


def to_color_board(board: List[List[Agent]]):
    red_color = (255, 0, 0)
    blue_color = (0, 0, 255)
    black_color = (0, 0, 0)

    color_mapper = {
        Agent.BLUE: blue_color,
        Agent.RED: red_color,
        Agent.NONE: black_color,
    }

    color_board = [[color_mapper[agent] for agent in row] for row in board]
    return np.array(color_board, dtype=np.uint8)


def draw_board(screen: pygame.Surface, board: List[List[Agent]]):
    color_board = to_color_board(board)
    surface = pygame.surfarray.make_surface(np.swapaxes(color_board, 0, 1))
    scaled = pygame.transform.scale(surface, screen.get_size())
    screen.blit(scaled, (0, 0))
    pygame.display.flip()


def simulate(
    rows: int = 256,
    cols: int = 256,
    iterations: int = 1_500_000,
    steps_per_frame: int = 15_000,
    window_size: int = 768,
):
    pygame.init()
    screen = pygame.display.set_mode((window_size, window_size))
    clock = pygame.time.Clock()

    board, empty_cells = make_board(rows, cols)
    done_steps = 0
    paused = False
    running = True

    pygame.display.set_caption(f"Schelling | 0 / {iterations:,}")
    draw_board(screen, board)

    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_SPACE:
                    paused = not paused
                elif event.key == pygame.K_r:
                    board, empty_cells = make_board(rows, cols)
                    done_steps = 0
                    pygame.display.set_caption(
                        f"Schelling | 0 / {iterations:,}")
                    draw_board(screen, board)

        if not paused and done_steps < iterations:
            batch = min(steps_per_frame, iterations - done_steps)
            for _ in range(batch):
                iteration(board, empty_cells)
            done_steps += batch
            pygame.display.set_caption(
                f"Schelling | {done_steps:,} / {iterations:,}")
            draw_board(screen, board)

        clock.tick(60)

    pygame.quit()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Schelling city model simulation",
    )

    parser.add_argument("-size", type=int, default=128, help="board size")
    parser.add_argument("-iter", type=int, default=1_500_000,
                        help="number of iterations")
    parser.add_argument("-batch", type=int, default=15_000,
                        help="steps per frame")
    parser.add_argument("-window", type=int, default=768,
                        help="window size in pixels")
    parser.add_argument("-seed", type=int, default=None, help="PRNG seed")

    cmd_args = parser.parse_args()

    random.seed(cmd_args.seed)
    simulate(
        rows=cmd_args.size,
        cols=cmd_args.size,
        iterations=cmd_args.iter,
        steps_per_frame=cmd_args.batch,
        window_size=cmd_args.window,
    )
