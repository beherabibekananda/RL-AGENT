import numpy as np
import matplotlib.pyplot as plt
import pickle
from environment import GridWorld
from agent import QLearningAgent

def visualize_path(model_path="q_table.pkl"):
    # Load the trained model and environment config
    with open(model_path, "rb") as f:
        data = pickle.load(f)
    
    q_table = data["q_table"]
    obstacles = data["obstacles"]
    start_pos = data["start_pos"]
    goal_pos = data["goal_pos"]
    size = data["grid_size"]
    
    # Recreate the environment with the SAME obstacles
    env = GridWorld(size=size, obstacle_count=len(obstacles))
    env.obstacles = obstacles
    env.start_pos = start_pos
    env.goal_pos = goal_pos
    env.agent_pos = start_pos
    
    # Run one episode greedily (epsilon=0) to see the learned path
    state = env.reset()
    path = [state]
    done = False
    max_steps = 100
    
    # We can use the agent class or just use the Q-table directly
    # Using Q-table directly for simplicity
    
    print("Tracing best path...")
    for _ in range(max_steps):
        # Greedy action selection from Q-table
        action = np.argmax(q_table[state])
        
        next_state, _, done = env.step(action)
        path.append(next_state)
        state = next_state
        
        if done:
            print("Goal reached!")
            break
    else:
        print("Goal NOT reached (max steps exceeded).")

    # Plotting
    grid = np.zeros((size, size))
    
    # Mark obstacles
    for obs in obstacles:
        grid[obs[0], obs[1]] = -1  # Value for obstacles
    
    # Mark path
    path_grid = np.zeros((size, size))
    for step, pos in enumerate(path):
        # Gradient for path to show direction (older steps are darker)
        # We start from 0.5 to 1.0
        val = 0.5 + 0.5 * (step / len(path))
        path_grid[pos[0], pos[1]] = val
        
    fig, ax = plt.subplots()
    
    # Create valid cdata for imshow
    # Background (0) = White
    # Obstacles (-1) = Black/Red
    # Path (>0) = Blue gradient
    
    # Let's just plot obstacles and overlay path
    # Draw grid
    for x in range(size):
        for y in range(size):
            rect = plt.Rectangle((y - 0.5, x - 0.5), 1, 1, fill=False, color='gray', linewidth=0.5)
            ax.add_patch(rect)
    
    # Draw obstacles
    for obs in obstacles:
        rect = plt.Rectangle((obs[1] - 0.5, obs[0] - 0.5), 1, 1, fill=True, color='black')
        ax.add_patch(rect)
        
    # Draw start and goal
    rect = plt.Rectangle((start_pos[1] - 0.5, start_pos[0] - 0.5), 1, 1, fill=True, color='green', alpha=0.5)
    ax.add_patch(rect)
    ax.text(start_pos[1], start_pos[0], 'S', ha='center', va='center', color='white', fontweight='bold')
    
    rect = plt.Rectangle((goal_pos[1] - 0.5, goal_pos[0] - 0.5), 1, 1, fill=True, color='gold', alpha=0.5)
    ax.add_patch(rect)
    ax.text(goal_pos[1], goal_pos[0], 'G', ha='center', va='center', color='black', fontweight='bold')
    
    # Draw path
    # Extract x and y coordinates for plotting line
    y_coords = [p[0] for p in path]
    x_coords = [p[1] for p in path]
    
    ax.plot(x_coords, y_coords, color='blue', linewidth=2, marker='o', markersize=4, alpha=0.7)
    
    # Settings
    ax.set_xlim(-0.5, size - 0.5)
    ax.set_ylim(size - 0.5, -0.5) # Invert Y axis to match matrix coordinates
    ax.set_aspect('equal')
    ax.set_title('RL Agent Path')
    plt.axis('off')
    
    plt.savefig('result.png')
    print("Solution saved as 'result.png'")
    # plt.show() # Can't show GUI in this environment usually

if __name__ == "__main__":
    visualize_path()
