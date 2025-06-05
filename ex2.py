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
OPEN_DOOR_REWARD = 10
PUSH_BLOCK_REWARD = 3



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
        self.agent_loc = game._agent_pos
        self.plates_by_type = defaultdict(list)
        self.doors_by_type = defaultdict(list)
        self.find_plate_and_door_types(game._map)
        self.goal_loc = self.find_goal(game._map)
        self.states = set()
        self.transitions = {}
        self.create_all_states_transitions(game.get_current_state(),
                                           game.get_max_steps())
        self.V = {s: 0 for s in self.states}
        self.pi = {s: "D" for s in self.states}
        self.create_optimal_policy()
        self.print_policy()
        # self.print_transitions()

    def choose_next_action(self, state):
        """Choose next action for a pressure plate game given the current state of the game.
        """
        board, agent_loc, steps, done, successful = state
        if done or successful:
            return None
        return  self.pi.get(board.tobytes(), None)

    def create_all_states_transitions(self, init_mutable_state, max_steps):
        queue = deque()
        game_map, agent_loc, _, _, _ = init_mutable_state
        byte_map = game_map.tobytes()
        self.states.add(byte_map)
        queue.append((game_map, agent_loc, 0))
        while queue:
            game_map, agent_loc, steps = queue.popleft()

            if agent_loc == self.goal_loc or steps > max_steps:
                continue

            moves = self.successors(game_map, agent_loc)
            for next_map, next_pos, action, reward in moves:
                byte_map = next_map.tobytes()
                self.transitions[(game_map.tobytes(), action)] = (
                    byte_map, reward)
                if byte_map not in self.states:
                    self.states.add(byte_map)
                    queue.append((next_map, next_pos, steps + 1))

    def successors(self, game_map, agent_loc):
        successors = []
        actions = {"U": (1, 0), "D": (-1, 0), "L": (0, -1), "R": (0, 1)}
        for action, (r, c) in actions.items():

            new_agent_loc = (agent_loc[0] + r, agent_loc[1] + c)
            if not (0 <= new_agent_loc[0] < self.rows and
                    0 <= new_agent_loc[1] < self.cols):
                continue
            target = game_map[new_agent_loc[0], new_agent_loc[1]]
            successor = None

            if target == GOAL:
                successor = self.handle_goal(game_map, agent_loc, new_agent_loc,
                                             action)
            elif target == FLOOR:
                successor = self.handle_floor(game_map, agent_loc,
                                              new_agent_loc,
                                              action)
            elif target in range(10, 20):
                successor = self.handle_block(game_map, agent_loc,
                                              new_agent_loc,
                                              r, c, target, action)

            if successor:
                successors.append(successor)

        return successors

    def handle_goal(self, board, agent_loc, new_agent_loc, action):
        board = board.copy()
        board[new_agent_loc] = AGENT_ON_GOAL
        board[agent_loc] = FLOOR
        reward = self.original_game._finished_reward - self.original_game._step_punishment
        return (board, new_agent_loc, action, reward)

    def handle_floor(self, board, agent_loc, new_agent_loc, action):
        board = board.copy()
        board[new_agent_loc] = AGENT
        board[agent_loc] = FLOOR
        reward = self.original_game._step_punishment
        return (board, new_agent_loc, action, reward)

    def handle_block(self, board, agent_loc, new_agent_loc, r, c,
                     target, action):
        board = board.copy()
        successor = None
        new_block_loc = (new_agent_loc[0] + r, new_agent_loc[1] + c)
        if not (0 <= new_block_loc[0] < self.rows and
                0 <= new_block_loc[1] < self.cols):
            return

        block_target = board[new_block_loc]
        reward = PUSH_BLOCK_REWARD + self.original_game._step_punishment

        if block_target == FLOOR:
            board[new_agent_loc] = AGENT
            board[agent_loc] = FLOOR
            board[new_block_loc] = target
            if not self.is_dead_end(board, new_block_loc):
                successor = (board, new_agent_loc, action, reward)
        elif block_target == target + 10:
            board[new_agent_loc] = AGENT
            board[agent_loc] = FLOOR
            board[new_block_loc] = target + 20
            reward += self.open_doors(board, target + 10)
            successor = (board, new_agent_loc, action, reward+OPEN_DOOR_REWARD)

        return successor

    def open_doors(self, board, pressure_plate):
        all_pressed = all(board[r, c] == pressure_plate + 10 for (r, c) in
                          self.plates_by_type[pressure_plate])
        if all_pressed:
            for (r, c) in self.doors_by_type[pressure_plate + 20]:
                board[r, c] = FLOOR
                return self.original_game._opening_door_reward[
                    pressure_plate - 10]
        return 0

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
        actions_space = ["U", "L", "R", "D"]
        new_V = {}
        for state in self.states:
            action = self.pi[state]
            new_value = 0

            for i, p in enumerate(
                    self.original_game._chosen_action_prob[action]):
                if p == 0:
                    continue
                next_state, reward = self.transitions.get(
                    (state, actions_space[i]), (None, 0))
                if next_state is None:
                    continue
                new_value += p * (reward + self.V[next_state])

            new_V[state] = new_value
        self.V = new_V

    def policy_improvement(self):
        """Improve the current policy based on the evaluated values."""
        actions_space = ["U", "L", "R", "D"]
        for state in self.states:
            best_action = None
            best_value = float('-inf')

            for action in actions_space:
                value = 0
                for i, p in enumerate(
                        self.original_game._chosen_action_prob[action]):
                    if p == 0:
                        continue
                    next_state, reward = self.transitions.get(
                        (state, actions_space[i]), (None, 0))
                    if next_state is None:
                        continue
                    value += p * (reward + self.V[next_state])

                if value > best_value:
                    best_value = value
                    best_action = action

            self.pi[state] = best_action

    def create_optimal_policy(self):
        for _ in range(
                self.original_game.get_max_steps()):  # Number of iterations for policy evaluation
            self.policy_evaluation()
            self.policy_improvement()

    def find_goal(self, map):
        pos = np.argwhere(map == GOAL)
        return tuple(pos[0]) if len(pos) > 0 else None

    def print_policy(self):
        """Print the policy: for each state, show the action chosen."""
        print("Policy:")
        for board_bytes, action in self.pi.items():
            board = np.frombuffer(board_bytes,
                                  dtype=self.original_game._map.dtype).reshape(
                self.original_game._map.shape)
            agent_pos = tuple(np.argwhere(
                (board == AGENT) | (board == AGENT_ON_GOAL)).flatten())
            print(f"\nAgent at: {agent_pos} | Action: {action}")

    def print_transitions(self):
        """Print the transitions: for each state-action pair, show the resulting state and reward."""
        print("Transitions len:" + str(len(self.transitions)))

    def is_dead_end(self, board, block_loc):
        r, c = block_loc
        directions = [(1, 0), (-1, 0), (0, -1), (0, 1)]
        for dr, dc in directions:
            ar, ac = r + dr, c + dc
            br, bc = r - dr, c - dc
            if (0 <= ar < self.rows and 0 <= ac < self.cols and
                0 <= br < self.rows and 0 <= bc < self.cols):
                cell_a = board[ar, ac]
                cell_b = board[br, bc]
                can_stand = (cell_a in (FLOOR, AGENT, AGENT_ON_GOAL) or
                             (40 <= cell_a < 50))
                can_push = (cell_b in (FLOOR, board[r, c] + 10) or
                            (40 <= cell_b < 50))
                if can_stand and can_push:
                    return False
        return True





