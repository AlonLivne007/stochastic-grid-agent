from collections import deque, defaultdict

import numpy as np

import pressure_plate

id = ["208688762"]
""" Rules """
BLANK = 0
WALL = 99
FLOOR = 98
AGENT = 1
GOAL = 2
AGENT_ON_GOAL = 3
PENALTY_DOOR_CLOSED = 5
ACTION_SPACE = ["U", "R", "D", "L"]

# LOCKED_DOORS = [40,...,49]
# PRESSED_PLATES = [30,...,39]
# PRESSURE_PLATES = [20,...,29]
# KEY_BLOCKS = [10,...,19]

class Controller:
    """This class is a controller for a pressure plate game."""

    def __init__(self, game: pressure_plate.Game):
        """Initialize controller for given game model.
        """
        self.original_game = game
        self.rows, self.cols = game._map.shape
        self.plates_by_type = defaultdict(list)
        self.doors_by_type = defaultdict(list)
        self.find_plate_and_door_types(game._map)
        self.all_states = self.create_all_states(game.get_current_state(),
                                                 game.get_max_steps())
        self.V = {s: 0 for s in self.all_states}
        self.pi = {s: "U" for s in self.all_states}
        self.create_optimal_policy()

    def choose_next_action(self, state):
        """Choose next action for a pressure plate game given the current state of the game.
        """
        return np.random.choice(["U", "R", "D", "L"])

    def create_all_states(self, init_mutable_state, max_steps):
        visited = set()
        queue = deque()
        game_map, agent_loc, _, _, _ = init_mutable_state
        byte_map = game_map.tobytes()
        visited.add(byte_map)
        queue.append((game_map, agent_loc, 0))
        while queue:
            game_map, agent_loc, steps = queue.popleft()

            if steps > max_steps:
                continue
            moves = self.successors(game_map, agent_loc)
            for next_map, next_pos in moves:
                byte_map = next_map.tobytes()
                if byte_map not in visited:
                    visited.add(byte_map)
                    queue.append((next_map, next_pos, steps + 1))

            return visited

    def successors(self, game_map, agent_loc):
        board = game_map.copy()
        successors = []
        actions = {"U": (-1, 0), "D": (1, 0), "L": (0, -1), "R": (0, 1)}
        for action, (r, c) in actions.items():

            new_agent_loc = (agent_loc[0] + r, agent_loc[1] + c)
            if not (0 <= new_agent_loc[0] < self.rows and
                    0 <= new_agent_loc[1] < self.cols):
                continue
            target = board[new_agent_loc[0], new_agent_loc[1]]

            clear = FLOOR
            if target == GOAL:
                successors.extend(
                    self.handle_goal(board, agent_loc, new_agent_loc, clear))
            if target == FLOOR:
                successors.extend(
                    self.handle_floor(board, agent_loc, new_agent_loc, clear, ))
            elif target in range(10, 20):
                successors.extend(
                    self.handle_block(board, agent_loc, new_agent_loc, r, c,
                                      clear, target))

        return successors

    def handle_goal(self, board, agent_loc, new_agent_loc, clear):
        board = board.copy()
        board[new_agent_loc] = AGENT_ON_GOAL
        board[agent_loc] = clear
        return [(board, new_agent_loc)]

    def handle_floor(self, board, agent_loc, new_agent_loc, clear):
        board = board.copy()
        board[new_agent_loc] = AGENT
        board[agent_loc] = clear
        return [(board, new_agent_loc)]

    def handle_block(self, board, agent_loc, new_agent_loc, r, c, clear,
                     target):
        board = board.copy()
        successors = []
        new_block_loc = (new_agent_loc[0] + r, new_agent_loc[1] + c)
        if not (0 <= new_block_loc[0] < self.rows and
                0 <= new_block_loc[1] < self.cols):
            return successors

        block_target = board[new_block_loc]

        if block_target == FLOOR:
            board[new_agent_loc] = AGENT
            board[agent_loc] = clear
            board[new_block_loc] = target
            successors.append((board, new_agent_loc))

        elif block_target == target + 10:
            board[new_agent_loc] = AGENT
            board[agent_loc] = clear
            board[new_block_loc] = target + 20
            self.open_doors(board, target + 10)
            successors.append((board, new_agent_loc))

        return successors

    def open_doors(self, board, pressure_plate):
        all_pressed = all(board[r, c] == pressure_plate + 10 for (r, c) in
                          self.plates_by_type[pressure_plate])
        if all_pressed:
            for (r, c) in self.doors_by_type[pressure_plate + 20]:
                board[r, c] = FLOOR

    def find_plate_and_door_types(self, board):
        """Initialize plates and doors by type from the given map."""
        for r in range(self.rows):
            for c in range(self.cols):
                cell = board[r, c]
                if cell in range(20, 30):  # Pressure plate
                    self.plates_by_type[cell].append((r, c))
                elif cell in range(40, 50):  # Locked door
                    self.doors_by_type[cell].append((r, c))



    def policy_evaluation(self):
        """Evaluate the current policy."""
        new_V = {}
        for state in self.all_states:
            action = self.pi[state]
            new_value = 0
            for i , p in enumerate(self.original_game._chosen_action_prob[action]):
                if p == 0:
                    continue
                next_state = self.get_next_state(state, ACTION_SPACE[i])
                if next_state is None:
                    continue
                reward = self.get_reward(state,next_state)
                new_value += p * (reward + self.V[next_state])
            new_V[state] = new_value
        self.V = new_V




    def policy_improvement(self):
        pass

    def create_optimal_policy(self):
        for _ in range(
                self.original_game.get_max_steps()):  # Number of iterations for policy evaluation
            self.policy_evaluation()
            self.policy_improvement()
