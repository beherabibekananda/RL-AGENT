from environment import GridWorld
from agent import QLearningAgent
import numpy as np
import pickle

def train(episodes=1000, max_steps=100, save_path="q_table.pkl"):
    env = GridWorld(size=10, obstacle_count=20) # Slightly harder map
    agent = QLearningAgent(state_space_size=env.state_space, action_space_size=env.action_space)

    print(f"Starting training on {env.size}x{env.size} grid with {env.obstacle_count} obstacles...")
    
    rewards_history = []

    for episode in range(episodes):
        state = env.reset()
        total_reward = 0
        done = False
        
        for step in range(max_steps):
            action = agent.choose_action(state)
            next_state, reward, done = env.step(action)
            
            agent.learn(state, action, reward, next_state)
            
            state = next_state
            total_reward += reward
            
            if done:
                break
        
        agent.decay_epsilon()
        rewards_history.append(total_reward)
        
        if (episode + 1) % 100 == 0:
            print(f"Episode {episode+1}/{episodes} - Reward: {total_reward} - Epsilon: {agent.epsilon:.3f}")

    print("Training finished.")
    
    # Save the trained Q-table and the environment configuration (obstacles)
    # We need to save obstacles to visualize the SAME map later
    data = {
        "q_table": agent.q_table,
        "obstacles": env.obstacles,
        "start_pos": env.start_pos,
        "goal_pos": env.goal_pos,
        "grid_size": env.size
    }
    
    with open(save_path, "wb") as f:
        pickle.dump(data, f)
    print(f"Model and map saved to {save_path}")

if __name__ == "__main__":
    train()
