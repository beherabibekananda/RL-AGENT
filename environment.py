import numpy as np

class GridWorld:
    def __init__(self, size=10, obstacle_count=15):
        self.size = size
        self.obstacle_count = obstacle_count
        self.state_space = (size, size)
        self.action_space = 4  # Up, Down, Left, Right
        self.start_pos = (0, 0)
        self.goal_pos = (size - 1, size - 1)
        self.obstacles = []
        self.obstacles = []
        self._generate_obstacles()
        self.agent_pos = self.start_pos

    def _generate_obstacles(self):
        # Generate random obstacles, ensuring they don't cover start or goal
        while len(self.obstacles) < self.obstacle_count:
            x = np.random.randint(0, self.size)
            y = np.random.randint(0, self.size)
            pos = (x, y)
            if pos != self.start_pos and pos != self.goal_pos and pos not in self.obstacles:
                self.obstacles.append(pos)

    def reset(self):
        """Resets the environment to the starting state."""
        self.agent_pos = self.start_pos
        return self.agent_pos

    def step(self, action):
        """
        Executes an action in the environment.
        Actions: 0: Up, 1: Down, 2: Left, 3: Right
        Returns: next_state, reward, done
        """
        x, y = self.agent_pos
        
        # Proposed movement
        if action == 0:   # Up
            x = max(0, x - 1)
        elif action == 1: # Down
            x = min(self.size - 1, x + 1)
        elif action == 2: # Left
            y = max(0, y - 1)
        elif action == 3: # Right
            y = min(self.size - 1, y + 1)
        
        next_pos = (x, y)
        
        reward = -1  # Step penalty to encourage efficiency
        done = False
        
        if next_pos == self.goal_pos:
            reward = 100
            done = True
        elif next_pos in self.obstacles:
            reward = -10
            # Agent stays in previous position if it hits a wall/obstacle? 
            # Or we can let it move there and terminate episode?
            # Let's say it bounces back for now, effectively wasting a turn.
            next_pos = self.agent_pos 
        
        self.agent_pos = next_pos
        return self.agent_pos, reward, done

    def render(self):
        """Simple text-based render for debugging."""
        grid = [['.' for _ in range(self.size)] for _ in range(self.size)]
        
        for obs in self.obstacles:
            grid[obs[0]][obs[1]] = 'X'
            
        start_x, start_y = self.start_pos
        grid[start_x][start_y] = 'S'
        
        goal_x, goal_y = self.goal_pos
        grid[goal_x][goal_y] = 'G'
        
        agent_x, agent_y = self.agent_pos
        grid[agent_x][agent_y] = 'A'
        
        print("-" * (self.size * 2 + 1))
        for row in grid:
            print("|" + " ".join(row) + "|")
        print("-" * (self.size * 2 + 1))
