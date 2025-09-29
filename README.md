# 🕵️‍♂️ MDP-Based Controller for Stochastic Grid Environment

This project implements a policy-based controller to navigate a stochastic environment, inspired by Markov Decision Process (MDP) principles.  
The controller interacts with a grid-based environment in which every action may result in unintended movement due to probabilistic transitions.

---

## 🎯 Goal

Guide the agent to reach a goal position on the grid by selecting actions based on a learned or computed policy, taking into account slippery behavior, rewards, and punishments.

---

## 🚀 How to Run

You can run the example problems using the provided checker:

```bash
python3 check.py
```

You can also run the extended checker:

```bash
python3 check2.py
```

Or evaluate manually by loading a custom environment model and calling:

```bash
python3 ex2.py
```

---

## 📁 Project Files

- `ex2.py` – Main implementation file containing the `Controller` class and action selection logic.
- `check.py` – Script to validate the policy on a few predefined problems.
- `check2.py` – Extended test cases for policy evaluation.
- `pressure_plate.py` – Game environment logic (e.g., grid updates, transitions, door handling).
- `results.txt` & `results2.txt` – Output logs for various test runs.

---

## 🧠 Key Concepts

- **Stochastic transitions**: The agent may not move in the intended direction due to environment probabilities.
- **Reward shaping**: Rewards for reaching goals, opening doors, and step penalties are handled via the environment model.
- **Controller logic**: Implemented in `Choose_next_action()` in `ex2.py`, deciding the best next move given the current state.

---

## 🔍 Example Model Parameters

The environment model includes:
- `chosen_action_prob`: dictionary defining probabilities of slipping in each direction.
- `finished_reward`: reward when goal is reached.
- `opening_door_reward`: reward/punishment for opening colored doors.
- `step_punishment`: negative value subtracted per step taken.
- `seed`: seed for reproducible randomness.

---

## 📈 Sample Results

The controller was tested on a range of environments. Some example outcomes:

```
Problem 1:  Finished in 27 steps. Reward = 301
Problem 3:  Finished in 23 steps. Reward = 309
Problem 5:  Finished in 50 steps. Reward = 266
Problem 6:  Finished in 79 steps. Reward = 215
Problem 9:  Finished in 120 steps. Reward = 194
```

Even under difficult conditions, the controller demonstrates effective pathfinding while minimizing penalties.  

---

## 📌 Notes

- All logic and decision-making are encapsulated within the `Controller` class.
- The controller handles arbitrary environments with varying grid sizes (up to 20x20) and door configurations.
- Supports reproducibility through seeded randomness.

---


## ✍️ Author

Alon Livne
