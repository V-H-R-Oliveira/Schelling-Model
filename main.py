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
    empty_cells_limit = round(cells * 0.1)
    total_agents = (cells - empty_cells_limit) // 2

    agents = (
        [Agent.NONE] * empty_cells_limit
        + [Agent.RED] * total_agents
        + [Agent.BLUE] * total_agents
    )

    random.shuffle(agents)

    board = []
    agent_index = 0

    for _ in range(rows):
        row = []

        for _ in range(cols):
            if agent_index >= len(agents):
                break

            row.append(agents[agent_index])
            agent_index += 1

        board.append(row)

    return board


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
    neighbors = []

    try:
        above = board[row - 1][col]
        neighbors.append(above)
    except IndexError:
        pass

    try:
        below = board[row + 1][col]
        neighbors.append(below)
    except IndexError:
        pass

    try:
        left = board[row][col - 1]
        neighbors.append(left)
    except IndexError:
        pass

    try:
        right = board[row][col + 1]
        neighbors.append(right)
    except IndexError:
        pass

    try:
        diag_neighbor = board[row - 1][col - 1]
        neighbors.append(diag_neighbor)
    except IndexError:
        pass

    try:
        diag_neighbor = board[row - 1][col + 1]
        neighbors.append(diag_neighbor)
    except IndexError:
        pass

    try:
        diag_neighbor = board[row + 1][col - 1]
        neighbors.append(diag_neighbor)
    except IndexError:
        pass

    try:
        diag_neighbor = board[row + 1][col + 1]
        neighbors.append(diag_neighbor)
    except IndexError:
        pass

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


def find_empty_house(board: List[List[Agent]]):
    empty_house_positions = [
        (i, j)
        for i, row in enumerate(board)
        for j, agent in enumerate(row)
        if agent == Agent.NONE
    ]
    random_empty_house = random.randint(0, len(empty_house_positions) - 1)
    return empty_house_positions[random_empty_house]


def occupy_empty_house(board: List[List[Agent]], agent_position: Tuple[int, int]):
    agent_row, agent_col = agent_position
    empty_house_row, empty_house_col = find_empty_house(board)
    board[agent_row][agent_col], board[empty_house_row][empty_house_col] = (
        board[empty_house_row][empty_house_col],
        board[agent_row][agent_col],
    )


def iteration(board: List[List[Agent]]):
    agent, position = get_random_agent(board)
    neighbors = get_agent_neighbors(board, position)

    if not is_happy(agent, neighbors):
        occupy_empty_house(board, position)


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
    board = make_board(rows, cols)

    save_board_image(board, f"initial_{rows}_{cols}_{iterations}_board.png")

    for _ in tqdm(range(iterations)):
        iteration(board)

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
