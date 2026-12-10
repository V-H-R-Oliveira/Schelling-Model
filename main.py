import random
import argparse

from typing import List, Tuple
from enum import IntEnum

from PIL import Image
from tqdm import tqdm
import numpy as np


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


def save_board_image(board: List[List[Agent]], image_name: str):
    color_board = to_color_board(board)
    image = Image.fromarray(color_board)
    image.save(image_name)


def simulate(rows: int = 5, cols: int = 5, iterations: int = 10):
    board, empty_cells = make_board(rows, cols)

    save_board_image(board, f"initial_{rows}_{cols}_{iterations}_board.png")

    for _ in tqdm(range(iterations)):
        iteration(board, empty_cells)

    save_board_image(board, f"final_{rows}_{cols}_{iterations}_board.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Schelling city model simulation",
    )

    parser.add_argument("-size", default=32, help="board size")
    parser.add_argument("-iter", default=1000, help="number of iterations")
    parser.add_argument("-seed", default=None, help="PRNG seed")

    cmd_args = parser.parse_args()

    random.seed(cmd_args.seed)
    simulate(
        rows=int(cmd_args.size), cols=int(cmd_args.size), iterations=int(cmd_args.iter)
    )
