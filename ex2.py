from collections import deque, defaultdict
from heapq import heappush, heappop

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
PENALTY_DOOR_CLOSED = 3

EXPANSION_DEPTH = 5

OPEN_DOOR_REWARD = 30
PUSH_BLOCK_REWARD = 0
GOAL_REWARD = 100
OPTIMAL_REWARD_PATH = 20
NO_SATE_REWARD = 0
DEAD_END_REWARD = -50
RISKY_REWARD = -10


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
        self.goal_loc = self.find_goal(game._map)
        self.gamma = 0.9

        self.states = set()
        self.transitions = {}
        self.optimal_path = set()
        self.dead_ends = set()

        start_map, start_pos, *_ = game.get_current_state()
        path = self.a_star_search(start_map, start_pos, self.goal_loc)
        print("Path found:", len(path))

        self.expand_mdp_around_path(path, EXPANSION_DEPTH)
        # self.create_all_states_transitions(game.get_current_state(), depth)
        print("States found:", len(self.states))
        self.v = {s: 0 for s in self.states}
        self.pi = {s: "D" for s in self.states}
        self.policy_iteration()
        # self.value_iteration()
        self.last_action = "D"
        # self.opposite = {"D":"U", "U": "D", "L": "R", "R": "L"}
        self.last_pos = game.get_current_state()[1]
        self.opposite = {(0, -1): "R", (0, 1): "L", (1, 0): "D", (-1, 0): "U", }

    def choose_next_action(self, state):
        """Choose next action for a pressure plate game given the current state of the game.
        """
        board, agent_loc, steps, done, successful = state
        action = self.pi.get((board.tobytes(), agent_loc), None)
        if action is None:
            current_pos = state[1]
            action = self.opposite.get((current_pos[0] - self.last_pos[0],
                                    current_pos[1] - self.last_pos[1]), self.last_action)
        self.last_pos = state[1]
        self.last_action = action
        return action

    def expand_mdp_around_path(self, path, depth):
        queue = deque()
        for byte_map, base_pos in path:
            base_map = np.frombuffer(byte_map,
                                     dtype=self.original_game._map.dtype).reshape(
                self.original_game._map.shape)
            self.states.add((byte_map, base_pos))
            queue.append((base_map, base_pos, 0))

        while queue:
            current_map, current_pos, steps = queue.popleft()
            if current_pos == self.goal_loc or steps > depth:
                continue
            current_state = (current_map.tobytes(), current_pos)
            for next_map, next_pos, action, reward in self.successors(
                    current_map, current_pos, current_state):
                next_state = (next_map.tobytes(), next_pos)
                self.transitions[(current_state, action)] = (next_state, reward)
                if next_state not in self.states:
                    self.states.add(next_state)
                    queue.append((next_map, next_pos, steps + 1))

    def policy_evaluation(self):
        actions_space = ["U", "L", "R", "D"]
        new_v = {}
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
                    new_value += NO_SATE_REWARD * p
                    if next_state in self.dead_ends:
                        new_value += DEAD_END_REWARD * p
                else:
                    new_value += p * (reward + self.gamma * self.v[
                        next_state])  # Apply gamma here
                    if (state, next_state) in self.optimal_path:
                        new_value += OPTIMAL_REWARD_PATH * p
            new_v[state] = new_value
        self.v = new_v

    def policy_improvement(self):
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
                        value += NO_SATE_REWARD * p
                        if next_state in self.dead_ends:
                            value += DEAD_END_REWARD * p
                    else:
                        value += p * (reward + self.gamma * self.v[
                            next_state])
                        if (state, next_state) in self.optimal_path:
                            value += OPTIMAL_REWARD_PATH * p
                if value > best_value:
                    best_value = value
                    best_action = action
            self.pi[state] = best_action

    def policy_iteration(self):
        for _ in range(
                self.original_game.get_max_steps()):  # Or more, e.g., 500, depends on complexity
            old_v = self.v.copy()  # Optional: check for convergence
            self.policy_evaluation()
            self.policy_improvement()
            # Optional: check for convergence (if no significant change in V, break)
            if max(abs(old_v[s] - self.v[s]) for s in self.states) < 1e-6:
                break

    def value_iteration(self):
        for _ in range(
                self.original_game.get_max_steps()):  # Number of iterations for value iteration
            actions_space = ["U", "L", "R", "D"]
            new_v = {}
            for state in self.states:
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
                            value += NO_SATE_REWARD * p
                        else:
                            value += p * (reward + self.gamma * self.v[
                                next_state])
                    if value > best_value:
                        best_value = value
                    new_v[state] = best_value
            self.v = new_v
            if max(abs(new_v[s] - self.v[s]) for s in self.states) < 0.001:
                break
        self.policy_improvement()

    def successors(self, current_map, current_pos, current_state):
        successors = []
        actions = {"U": (1, 0), "D": (-1, 0), "L": (0, -1), "R": (0, 1)}
        for action, (r, c) in actions.items():
            if (current_state, action) in self.transitions:
                continue
            new_agent_loc = (current_pos[0] + r, current_pos[1] + c)
            if not (0 <= new_agent_loc[0] < self.rows and
                    0 <= new_agent_loc[1] < self.cols):
                continue

            target = current_map[new_agent_loc[0], new_agent_loc[1]]
            successor = None
            if target == GOAL:
                successor = self.handle_goal(current_map, current_pos,
                                             new_agent_loc, action)
            elif target == FLOOR:
                successor = self.handle_floor(current_map, current_pos,
                                              new_agent_loc, action)
            elif target in range(10, 20):
                successor = self.handle_block(current_map, current_pos,
                                              new_agent_loc, r, c, target,
                                              action)
            if successor:
                successors.append(successor)

        return successors

    def handle_goal(self, board, agent_loc, new_agent_loc, action):
        board = board.copy()
        board[new_agent_loc] = AGENT_ON_GOAL
        board[agent_loc] = FLOOR
        reward = self.original_game._finished_reward + self.original_game._step_punishment + GOAL_REWARD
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
            if not self.is_dead_end(board, new_block_loc, target):
                if self.is_risky(board, new_block_loc, target):
                    reward += RISKY_REWARD
                successor = (board, new_agent_loc, action, reward)
            else:
                self.dead_ends.add((board.tobytes(), new_agent_loc))
        elif block_target == target + 10:
            board[new_agent_loc] = AGENT
            board[agent_loc] = FLOOR
            board[new_block_loc] = target + 20
            reward += self.open_doors(board, target + 10)
            successor = (
                board, new_agent_loc, action, reward)

        return successor

    def open_doors(self, board, pressure_plate):
        all_pressed = all(board[r, c] == pressure_plate + 10 for (r, c) in
                          self.plates_by_type[pressure_plate])
        if all_pressed:
            for (r, c) in self.doors_by_type[pressure_plate + 20]:
                board[r, c] = FLOOR
            return self.original_game._opening_door_reward[
                pressure_plate - 10] + OPEN_DOOR_REWARD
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

    def find_goal(self, map):
        pos = np.argwhere(map == GOAL)
        return tuple(pos[0]) if len(pos) > 0 else None

    def is_dead_end(self, board, block_loc, key):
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
                             (40 <= cell_a < 50 and cell_a != key + 30) or 10 <= cell_a < 19)
                can_push = (cell_b in (FLOOR, board[r, c] + 10) or
                            (40 <= cell_b < 50 and cell_b != key + 30) or 10 <= cell_a < 19)
                if can_stand and can_push:
                    return False
        return True

    def is_risky(self, board, block_loc, key):
        r, c = block_loc
        directions = [(1, 0), (-1, 0), (0, -1), (0, 1)]
        for dr, dc in directions:
            ar, ac = r + dr, c + dc
            br, bc = r - dr, c - dc
            if (0 <= ar < self.rows and 0 <= ac < self.cols and
                    0 <= br < self.rows and 0 <= bc < self.cols):
                cell_a = board[ar, ac]
                cell_b = board[br, bc]
                can_stand = cell_a in (FLOOR, AGENT)
                can_push = cell_b in (FLOOR, board[r, c] + 10)
                if can_stand and can_push:
                    return False
        return True

    def h(self, game_map, agent_pos):

        goal_r, goal_c = self.goal_loc
        agent_r, agent_c = agent_pos
        dist = abs(goal_r - agent_r) + abs(goal_c - agent_c)

        penalty = 0
        for door_type, door_cells in self.doors_by_type.items():
            for r, c in door_cells:
                if game_map[r, c] == door_type:
                    penalty += PENALTY_DOOR_CLOSED

        return dist + penalty

    def a_star_search(self, start_map, start_pos, goal_pos):
        frontier = []
        heappush(frontier, (0, (start_map.tobytes(), start_pos)))

        came_from = {}
        g_cost = {(start_map.tobytes(), start_pos): 0}

        while frontier:
            _, current_state_tuple = heappop(frontier)
            current_map_bytes, current_pos = current_state_tuple
            current_map = np.frombuffer(current_map_bytes,
                                        dtype=self.original_game._map.dtype).reshape(
                self.original_game._map.shape)

            if current_pos == goal_pos and current_map[
                current_pos] == AGENT_ON_GOAL:
                # Reconstruct path in reverse (from goal to start)
                path_in_reverse_order = []
                temp_map_bytes, temp_pos = current_map_bytes, current_pos
                # Continue reconstructing until we reach the start state, which won't have an entry in came_from
                while (temp_map_bytes, temp_pos) in came_from:
                    path_in_reverse_order.append((temp_map_bytes, temp_pos))
                    temp_map_bytes, temp_pos = came_from[
                        (temp_map_bytes, temp_pos)]
                path_in_reverse_order.append((start_map.tobytes(), start_pos))
                path = path_in_reverse_order[::-1]
                for i in range(len(path) - 1):
                    self.optimal_path.add(((path[i][0], path[i][1]),
                                           (path[i + 1][0], path[i + 1][1])))
                return path

            for next_map, next_pos, action, _ in self.successors(current_map,
                                                                 current_pos, (
                                                                 current_map_bytes,
                                                                 current_pos)):
                next_map_bytes = next_map.tobytes()
                new_g_cost = g_cost[
                                 (current_map_bytes, current_pos)] + 1

                if (next_map_bytes, next_pos) not in g_cost or new_g_cost < \
                        g_cost[(next_map_bytes, next_pos)]:
                    g_cost[(next_map_bytes, next_pos)] = new_g_cost
                    f_cost = new_g_cost + self.h(next_map, next_pos)
                    heappush(frontier, (f_cost, (next_map_bytes, next_pos)))
                    came_from[(next_map_bytes, next_pos)] = (
                        current_map_bytes, current_pos)

        return None  # No path found



    def print_policy(self):
        print("Policy:")
        for (board_bytes, agent_pos), action in self.pi.items():
            print(f"\nAgent at: {agent_pos} | Action: {action}")

    def print_transitions(self):
        for ((board_bytes, agent_pos), action), (
                (next_board_bytes, next_agent_pos),
                reward) in self.transitions.items():
            print(
                f"State: {agent_pos} | Action: {action} | Next State: {next_agent_pos} | Reward: {reward}")

    def print_state(self, state, action):
        board_bytes, agent_pos = state
        dtype = self.original_game._map.dtype
        board = np.frombuffer(board_bytes, dtype=dtype).reshape(self.rows,
                                                                self.cols)
        print("Current State:")
        print("Board:")
        print(board)
        print("Agent Position:", agent_pos)
        print("Action:", action)

    # def create_all_states_transitions(self, init_mutable_state, max_depth):
    #     queue = deque()
    #     game_map, agent_loc, _, _, _ = init_mutable_state
    #     byte_map = game_map.tobytes()
    #     state = (byte_map, agent_loc)
    #     self.states.add(state)
    #     queue.append((game_map, agent_loc, 0))
    #     while queue:
    #         game_map, agent_loc, steps = queue.popleft()
    #
    #         if agent_loc == self.goal_loc or steps > max_depth:
    #             continue
    #
    #         moves = self.successors(game_map, agent_loc)
    #         for next_map, next_pos, action, reward in moves:
    #             curr_state = (game_map.tobytes(), agent_loc)
    #             next_state = (next_map.tobytes(), next_pos)
    #             self.transitions[(curr_state, action)] = (
    #                 next_state, reward)
    #             if next_state not in self.states:
    #                 self.states.add(next_state)
    #                 queue.append((next_map, next_pos, steps + 1))


# def gbfs_search(self, start_map, start_pos, goal_pos):
    #     """
    #     Performs Greedy Best-First Search from start to goal using Manhattan distance + door penalty heuristic.
    #     This algorithm does not guarantee an optimal path but can be faster.
    #
    #     :param start_map: numpy.ndarray - the initial board state
    #     :param start_pos: tuple - the initial agent position
    #     :param goal_pos: tuple - goal position
    #     :return: list of (map, pos) along the path
    #     """
    #     frontier = []  # Priority queue (min-heap)
    #     # For GBFS, the priority is just the heuristic cost
    #     heappush(frontier, (
    #         self.h(start_map, start_pos), (start_map.tobytes(), start_pos)))
    #
    #     came_from = {}  # (map_bytes, agent_pos) -> (prev_map_bytes, prev_agent_pos)
    #     # Visited set to avoid cycles and redundant processing
    #     visited = set()
    #     visited.add((start_map.tobytes(), start_pos))
    #
    #     while frontier:
    #         _, current_state_tuple = heappop(frontier)
    #         current_map_bytes, current_pos = current_state_tuple
    #         current_map = np.frombuffer(current_map_bytes,
    #                                     dtype=self.original_game._map.dtype).reshape(
    #             self.original_game._map.shape)
    #
    #         if current_pos == goal_pos and current_map[
    #             current_pos] == AGENT_ON_GOAL:
    #             # Reconstruct path
    #             path = []
    #             while (current_map_bytes, current_pos) in came_from:
    #                 path.append((current_map, current_pos))
    #                 current_map_bytes, current_pos = came_from[
    #                     (current_map_bytes, current_pos)]
    #                 current_map = np.frombuffer(current_map_bytes,
    #                                             dtype=self.original_game._map.dtype).reshape(
    #                     self.original_game._map.shape)
    #             path.append(
    #                 (current_map, current_pos))  # Add the starting state
    #             return path[
    #                    ::-1]  # Return reversed path to get from start to goal
    #
    #         for next_map, next_pos, action, _ in self.successors(
    #                 current_map, current_pos):
    #             next_map_bytes = next_map.tobytes()
    #             next_state_tuple = (next_map_bytes, next_pos)
    #
    #             if next_state_tuple not in visited:
    #                 visited.add(next_state_tuple)
    #                 heappush(frontier,
    #                          (self.h(next_map, next_pos), next_state_tuple))
    #                 came_from[next_state_tuple] = (
    #                     current_map_bytes, current_pos)
    #     return None  # No path found