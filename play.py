import gym
from Agents import QAgent
import numpy as np
from crawler_env import CrawlingRobotEnv

# Ask user to select action method
print("Select action method:")
print("1. Standard epsilon-greedy (fixed epsilon)")
print("2. Adaptive epsilon-greedy (decays based on reward convergence)")
print("3. Fast convergence (adaptive + experience replay + UCB exploration)")
print("4. Ultra-minimal Q-learning (maximum computational speed)")
choice = input("Enter your choice (1, 2, 3, or 4): ").strip()

action_method = "standard"
if choice == "2":
    action_method = "adaptive"
    print("Using adaptive epsilon-greedy method")
elif choice == "3":
    action_method = "fast"
    print("Using fast convergence method with experience replay and UCB exploration")
elif choice == "4":
    action_method = "minimal"
    print("Using ultra-minimal Q-learning method for maximum computational speed")
    print("Features: Fixed eps=0.5, alpha=0.2, no adaptive features, minimal overhead")
else:
    print("Using standard epsilon-greedy method")

# Ask user for render settings
print("\nRender settings:")
print("1. Always render (default)")
print("2. Start rendering when average reward reaches threshold")
print("3. Never render during training")
render_choice = input("Enter your choice (1, 2, or 3): ").strip()

render_threshold = None
start_rendering = True

if render_choice == "2":
    render_threshold = float(input("Enter average reward threshold to start rendering: "))
    start_rendering = False
    print(f"Will start rendering when average reward reaches {render_threshold}")
elif render_choice == "3":
    start_rendering = False
    print("No rendering during training")
else:
    print("Rendering enabled from start")

# Training Phase
env = CrawlingRobotEnv(render=start_rendering)
agent = QAgent(env, gamma=0.9)
agent.set_action_method(action_method)

all_rewards=0
current_state = env.reset()
total_reward = 0
i = 0
rendering_enabled = start_rendering

while i < 900000:
    i += 1
    action = agent.choose_action(current_state)
    next_state, reward, done, info = env.step(action)
    agent.learn(current_state, action, reward, next_state)
    current_state = next_state
    total_reward += reward

    if i % 1000 == 0:  # evaluation
        avg_reward = total_reward / i
        print(f"Step {i:,}: Average Reward = {avg_reward:.4f} | {agent.get_epsilon_info()}")
        
        # Check if we should start rendering
        if render_threshold is not None and not rendering_enabled and avg_reward >= render_threshold:
            print(f"\n*** RENDERING STARTED ***")
            print(f"Average reward {avg_reward:.4f} reached threshold {render_threshold}")
            print("*********************\n")
            # Create new environment with rendering enabled
            env = CrawlingRobotEnv(render=True)
            current_state = env.reset()
            rendering_enabled = True
        
        if avg_reward > 1.3:
            break

# Evaluation Phase
env = CrawlingRobotEnv(render=True)
current_state = env.reset()
total_reward = 0

# Set to greedy mode based on method
if action_method == "minimal":
    agent.minimal_eps = 0  # greedy for Method 4
else:
    agent.eps = 0  # greedy for other methods

i = 0
while True:
    i += 1
    action = agent.choose_action(current_state)
    next_state, reward, done, info = env.step(action)
    agent.learn(current_state, action, reward, next_state)
    current_state = next_state
    total_reward += reward

    if i % 5000 == 0:  # evaluation
        print("average_reward in last 5000 steps", total_reward / 5000)
        i = 0
        average_reward = 0