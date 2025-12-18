import numpy as np

class QLearningAgent:
    def __init__(self, state_space_size, action_space_size, alpha=0.1, gamma=0.99, epsilon=1.0, epsilon_decay=0.995, epsilon_min=0.01):
        self.state_space_size = state_space_size # tuple (rows, cols)
        self.action_space_size = action_space_size
        self.alpha = alpha     # Learning rate
        self.gamma = gamma     # Discount factor
        self.epsilon = epsilon # Exploration rate
        self.epsilon_decay = epsilon_decay
        self.epsilon_min = epsilon_min
        
        # Initialize Q-table with zeros
        # Dimensions: rows x cols x actions
        self.q_table = np.zeros(self.state_space_size + (self.action_space_size,))

    def choose_action(self, state):
        """Epsilon-greedy action selection."""
        if np.random.rand() < self.epsilon:
            return np.random.randint(self.action_space_size) # Explore
        else:
            # Exploit: choose best action for current state
            # state is (x, y)
            return np.argmax(self.q_table[state])

    def learn(self, state, action, reward, next_state):
        """
        Q-learning update rule:
        Q(s,a) = Q(s,a) + alpha * [reward + gamma * max(Q(s', a')) - Q(s,a)]
        """
        old_value = self.q_table[state][action]
        next_max = np.max(self.q_table[next_state])
        
        new_value = old_value + self.alpha * (reward + self.gamma * next_max - old_value)
        self.q_table[state][action] = new_value

    def decay_epsilon(self):
        """Reduce exploration rate over time."""
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)
