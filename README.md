# Implementation-of-Value-Iteration-for-Optimal-Policy-Computation-using-Gymnasium

---
## Aim

To implement the **Value Iteration** algorithm for solving a finite Markov Decision Process using the Gymnasium `FrozenLake-v1` environment, and to compute the optimal state-value function and optimal policy using the Bellman optimality equation.

---

## Problem Statement
Implement the Value Iteration algorithm on the FrozenLake environment to determine the optimal value of each state and derive the optimal policy that maximizes the expected cumulative reward. The algorithm should repeatedly update state values until convergence and then extract the best action for every state.




## Software Requirements
```
Python 
Gymnasium Library
NumPy
Jupyter Notebook/Google colab
```
## Environment Description

The environment is a 4×4 customized FrozenLake consisting of safe frozen cells (F), hole states (H), a start state (S), and a goal state (G). The agent begins at the Start (S) and must reach the Goal (G) while avoiding the holes. Since the environment uses is_slippery=True, the agent may not always move in the intended direction, making the environment stochastic. The Value Iteration algorithm is used to compute the optimal state-value function and the optimal policy for safely reaching the goal.
### Map Used:
```

     FFFS
     FHFH
     FHFF 
     GFFF

```
```
Where:

S – Start State
F – Frozen Surface (Safe)
H – Hole (Terminal State)
G – Goal State (Reward = 1)

Since is_slippery=True, the agent may move in unintended directions due to slippery ice, making the environment stochastic. 
```
## MDP Representation

#### States (S)
There are 16 states in a 4×4 FrozenLake grid.

S={0,1,2,…,15}
Each grid cell represents one state. The agent starts from the Start (S) state and aims to reach the Goal (G) state while avoiding Hole (H) states.

#### Actions (A)

There are four possible actions.
```
Action	Value
Left	0
Down	1
Right	2
Up	3
```
### Transition Probability (P)
The transition probability defines the likelihood of moving from one state to another after taking an action.
Since is_slippery=True, the environment is stochastic, meaning the agent may move in an unintended direction. Therefore, the next state depends on both the selected action and the slipping probability.
``` 
P(s′∣s,a)
```

### Reward Function (R)
```
Goal State = +1
Hole = 0
Frozen State = 0
Discount Factor (γ)
γ=0.99
```
The discount factor gives high importance to future rewards.

## Theory
Value Iteration is a dynamic programming algorithm used to solve Markov Decision Processes (MDPs) by repeatedly applying the Bellman Optimality Equation until the value function converges. In each iteration, the algorithm updates the value of every state by selecting the action that provides the maximum expected future reward. Once the values converge, the optimal policy is obtained by choosing the action with the highest value for each state.
The Bellman Optimality Equation is:

```
V(s) = max_a Σ P(s' | s, a) [R(s, a, s') + γV(s')]
```

## Algorithm

1. Create the customized FrozenLake-v1 environment using the modified map.
2. Initialize the value of all states to zero.
3. Set the discount factor (γ = 0.99) and convergence threshold (θ = 1e−8).
4. Compute the expected value for every possible action in each state using the Bellman Optimality Equation.
5. Update each state's value with the maximum expected action value.
6. Repeat the updates until the change in state values is less than the convergence threshold.
7. Extract the optimal policy by selecting the action with the highest expected value for each state.
8. Display the number of iterations, optimal state-value function, and optimal policy.


## Python Program

```python

import gymnasium as gym
import numpy as np

# -------------------------------------------------
# Create Modified FrozenLake Environment
# -------------------------------------------------

env_desc = [
    "FFFS",
    "FHFH",
    "FHFF",
    "GFFF"
]

env = gym.make("FrozenLake-v1", desc=env_desc, is_slippery=True)
env = env.unwrapped

# -------------------------------------------------
# Value Iteration with Policy
# -------------------------------------------------

def value_iteration(env, gamma=0.99, theta=1e-8):

    n_states = env.observation_space.n
    n_actions = env.action_space.n

    V = np.zeros(n_states)
    policy = np.zeros(n_states, dtype=int)

    iteration = 0

    while True:
        delta = 0
        new_V = np.zeros(n_states)

        for s in range(n_states):

            action_values = np.zeros(n_actions)

            for a in range(n_actions):
                for prob, next_state, reward, done in env.P[s][a]:

                    action_values[a] += prob * (
                        reward + gamma * V[next_state] * (not done)
                    )

            # Find best action and state value
            policy[s] = np.argmax(action_values)
            new_V[s] = np.max(action_values)

        delta = np.max(np.abs(new_V - V))
        V = new_V.copy()

        iteration += 1

        if delta < theta:
            break

    return V, policy, iteration

# -------------------------------------------------
# Run Value Iteration
# -------------------------------------------------

V, policy, iteration = value_iteration(env)

# -------------------------------------------------
# Display Output
# -------------------------------------------------

print("Name: ABDULRAWOOF ")
print("Register Number: 212224230003")
print("Value Iteration Completed")
print("Number of Iterations:", iteration)

print("\nOptimal State-Value Function:")
print(np.round(V.reshape(4, 4), 4))

action_symbols = {
    0: "L",
    1: "D",
    2: "R",
    3: "U"
}

policy_grid = np.array(
    [action_symbols[action] for action in policy]
).reshape(4, 4)

print("\nOptimal Policy:")
print(policy_grid)

env.close()

```

---

## Output

<img width="406" height="323" alt="image" src="https://github.com/user-attachments/assets/0751df34-d335-490b-976e-a6daf40b31d8" />

---

## Result
```text
Thus, the Value Iteration algorithm was successfully implemented using the modified FrozenLake environment. The algorithm calculated the optimal state-value function and derived the optimal policy using the Bellman Optimality Equation. The agent learns the best actions to reach the goal while avoiding holes, considering slippery transitions. Convergence was achieved after repeated iterations, producing the optimal value function and policy.
```
---

## Inference
```text
1. Environment (env_desc): A 4×4 FrozenLake grid was created with Start (S) at state 3, Goal (G) at state 12, and Holes (H) at states 5, 7 and 9.

2. Value Function: The algorithm calculated the optimal state-value function. The highest value obtained was approximately 0.9296, indicating states with better expected rewards for reaching the goal.

3. Optimal Policy: The policy was derived using the Bellman Optimality Equation and np.argmax(), selecting the best action for each state.

4. Grid and Movement: The agent follows the optimal directions: Left (L), Down (D), Right (R) and Up (U) to reach the goal while avoiding holes. Since is_slippery=True, movement may differ from the selected direction.

5. Changes and Convergence: Changing the Start, Goal and Hole positions changes the state values and optimal policy. Value Iteration repeatedly updates the value function until convergence, producing an improved policy for the modified environment.
```
---
