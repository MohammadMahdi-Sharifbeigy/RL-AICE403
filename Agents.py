import random
from collections import defaultdict, deque
import numpy as np
class QAgent():
    def __init__(self,env,gamma):
        
        self.gamma = 0.9
        self.env = env
        self.q_vals = defaultdict(lambda: np.array([0. for _ in range(env.action_space.n)]))
        self.alpha = 0.3  # Increased from 0.2
        self.eps = 0.5
        self.action_method = "standard"
        
        # Method 4: Ultra-minimal parameters
        self.minimal_alpha = 0.2  # Lower learning rate for Method 4
        self.minimal_eps = 0.5    # Fixed epsilon for Method 4
        
        # Adaptive learning rate parameters
        self.initial_alpha = 0.3
        self.min_alpha = 0.01
        self.alpha_decay = 0.9999
        self.adaptive_alpha = self.initial_alpha
        
        # Improved epsilon parameters for faster convergence
        self.initial_eps = 0.8  # Reduced from 0.9
        self.min_eps = 0.01
        self.decay_steps = 3  # Reduced from 4
        self.decay_factor = 2.5  # Reduced from 3
        self.current_decay_step = 0
        self.reward_history = []
        self.convergence_window = 300  # Further reduced for faster response
        self.convergence_threshold = 0.15  # More lenient threshold
        self.steps_since_last_decay = 0
        self.adaptive_eps = self.initial_eps
        
        # Additional convergence metrics
        self.reward_trend_window = 200
        self.min_improvement_rate = 0.001  # Minimum improvement per 1000 steps
        
        # Experience replay buffer
        self.replay_buffer = deque(maxlen=10000)
        self.replay_batch_size = 32
        self.replay_enabled = False
        
        # Q-value initialization improvement
        self.optimistic_init = 1.0  # Optimistic initialization
        self.q_vals = defaultdict(lambda: np.array([self.optimistic_init for _ in range(env.action_space.n)]))
        
        # Visit counters for adaptive learning
        self.visit_counts = defaultdict(lambda: np.array([0 for _ in range(env.action_space.n)]))
        self.total_steps = 0

    def choose_action(self,state):
        if self.action_method == "standard":
            return self._standard_epsilon_greedy(state)
        elif self.action_method == "adaptive":
            return self._adaptive_epsilon_greedy(state)
        elif self.action_method == "fast":
            return self._fast_epsilon_greedy(state)
        elif self.action_method == "minimal":
            return self._minimal_epsilon_greedy(state)
        else:
            return self._standard_epsilon_greedy(state)
    
    def _standard_epsilon_greedy(self, state):
        if random.random() < self.eps:
            # randomly select action from state
            action = np.random.choice(len(self.q_vals[state]))
        else:
            # greedily select action from state
            action = np.argmax(self.q_vals[state])
        return action
    
    def _adaptive_epsilon_greedy(self, state):
        if random.random() < self.adaptive_eps:
            # randomly select action from state
            action = np.random.choice(len(self.q_vals[state]))
        else:
            # greedily select action from state
            action = np.argmax(self.q_vals[state])
        return action
    
    def _fast_epsilon_greedy(self, state):
        # UCB-inspired exploration bonus
        if self.total_steps > 0:
            exploration_bonus = np.sqrt(2 * np.log(self.total_steps) / (self.visit_counts[state] + 1))
            ucb_values = self.q_vals[state] + 0.1 * exploration_bonus
        else:
            ucb_values = self.q_vals[state]
            
        if random.random() < self.adaptive_eps:
            # randomly select action from state
            action = np.random.choice(len(self.q_vals[state]))
        else:
            # Use UCB values for better exploration
            action = np.argmax(ucb_values)
        return action
    
    def _minimal_epsilon_greedy(self, state):
        """
        Method 4: Ultra-minimal epsilon-greedy with fixed parameters
        - Fixed eps = 0.5 (no adaptation)
        - Pessimistic Q-value initialization (0)
        - Minimal computational overhead
        """
        if random.random() < self.minimal_eps:
            # randomly select action from state
            action = np.random.choice(len(self.q_vals[state]))
        else:
            # greedily select action from state
            action = np.argmax(self.q_vals[state])
        return action
    
    def set_action_method(self, method):
        if method in ["standard", "adaptive", "fast", "minimal"]:
            self.action_method = method
            if method == "adaptive":
                self.adaptive_eps = self.initial_eps
                self.current_decay_step = 0
                self.reward_history = []
                self.steps_since_last_decay = 0
                print(f"Adaptive method initialized with eps: {self.adaptive_eps:.4f}")
            elif method == "fast":
                self.adaptive_eps = self.initial_eps
                self.current_decay_step = 0
                self.reward_history = []
                self.steps_since_last_decay = 0
                self.replay_enabled = True
                print(f"Fast convergence method initialized with eps: {self.adaptive_eps:.4f}, replay enabled")
            elif method == "minimal":
                # Reset to pessimistic initialization for Method 4
                self.q_vals = defaultdict(lambda: np.array([0. for _ in range(self.env.action_space.n)]))
                self.replay_enabled = False
                print(f"Ultra-minimal method initialized with fixed eps: {self.minimal_eps}, alpha: {self.minimal_alpha}")
                print("Using pessimistic Q-value initialization (0) and no adaptive features")
        else:
            print(f"Unknown method: {method}. Using 'standard' instead.")
            self.action_method = "standard"
    
    def enable_experience_replay(self, enable=True):
        self.replay_enabled = enable
        if enable:
            print("Experience replay enabled")
        else:
            print("Experience replay disabled")

        
    def learn(self, cur_state, action, reward, next_state):
        # Method 4: Ultra-minimal learning (skip most overhead)
        if self.action_method == "minimal":
            # Direct Q-learning update with minimal overhead
            maxqnew = np.max(self.q_vals[next_state])
            new_value = reward + self.gamma * maxqnew
            oldv = self.q_vals[cur_state][action] 
            self.q_vals[cur_state][action] = oldv + self.minimal_alpha * (new_value - oldv)
            return
        
        # Standard learning for other methods
        self.total_steps += 1
        self.visit_counts[cur_state][action] += 1
        
        # Store experience for replay
        experience = (cur_state, action, reward, next_state)
        self.replay_buffer.append(experience)
        
        # Main Q-learning update
        self._update_q_value(cur_state, action, reward, next_state)
        
        # Experience replay
        if self.replay_enabled and len(self.replay_buffer) >= self.replay_batch_size:
            if self.total_steps % 4 == 0:  # Replay every 4 steps
                self._experience_replay()
        
        # Update adaptive parameters
        if self.action_method in ["adaptive", "fast"]:
            self._update_adaptive_epsilon(reward)
            self._update_adaptive_alpha()
    
    def _update_q_value(self, cur_state, action, reward, next_state):
        maxqnew = np.max(self.q_vals[next_state])
        new_value = reward + self.gamma * maxqnew
        
        # Use adaptive alpha if available
        learning_rate = self.adaptive_alpha if hasattr(self, 'adaptive_alpha') else self.alpha
        
        # Adaptive learning rate based on visit count
        if self.action_method == "fast":
            visit_based_alpha = learning_rate / (1 + 0.001 * self.visit_counts[cur_state][action])
            learning_rate = max(self.min_alpha, visit_based_alpha)
        
        oldv = self.q_vals[cur_state][action]
        self.q_vals[cur_state][action] = oldv + learning_rate * (new_value - oldv)
    
    def _experience_replay(self):
        # Sample random batch from replay buffer
        batch_size = min(self.replay_batch_size, len(self.replay_buffer))
        batch = random.sample(self.replay_buffer, batch_size)
        
        for cur_state, action, reward, next_state in batch:
            self._update_q_value(cur_state, action, reward, next_state)
    
    def _update_adaptive_alpha(self):
        # Decay learning rate over time
        self.adaptive_alpha = max(self.min_alpha, self.adaptive_alpha * self.alpha_decay)
    
    def _update_adaptive_epsilon(self, reward):
        self.reward_history.append(reward)
        self.steps_since_last_decay += 1
        
        # Only check for convergence after we have enough history
        if len(self.reward_history) >= self.convergence_window:
            # Keep only recent rewards for efficiency
            if len(self.reward_history) > self.convergence_window * 2:
                self.reward_history = self.reward_history[-self.convergence_window:]
            
            # Multiple convergence criteria - if ANY is met, decay epsilon
            should_decay = False
            decay_reason = ""
            
            recent_rewards = self.reward_history[-self.convergence_window:]
            reward_std = np.std(recent_rewards)
            reward_mean = np.mean(recent_rewards)
            
            # Criterion 1: Coefficient of variation (original)
            if abs(reward_mean) > 0.001:
                cv = reward_std / abs(reward_mean)
            else:
                cv = reward_std
            
            if cv < self.convergence_threshold:
                should_decay = True
                decay_reason = f"Low variance (CV: {cv:.4f})"
            
            # Criterion 2: Reward trend flattening
            if len(self.reward_history) >= self.reward_trend_window:
                trend_rewards = self.reward_history[-self.reward_trend_window:]
                mid_point = len(trend_rewards) // 2
                early_avg = np.mean(trend_rewards[:mid_point])
                late_avg = np.mean(trend_rewards[mid_point:])
                improvement = late_avg - early_avg
                
                if abs(improvement) < self.min_improvement_rate:
                    should_decay = True
                    decay_reason = f"Reward plateau (improvement: {improvement:.4f})"
            
            # Criterion 3: Force decay after enough steps without decay
            min_steps_between_decays = self.convergence_window * 2
            if self.steps_since_last_decay > min_steps_between_decays:
                should_decay = True
                decay_reason = f"Time-based decay (steps: {self.steps_since_last_decay})"
            
            # Apply decay if any criterion is met
            if should_decay and self.current_decay_step < self.decay_steps and self.adaptive_eps > self.min_eps:
                old_eps = self.adaptive_eps
                self.adaptive_eps = max(self.min_eps, self.adaptive_eps / self.decay_factor)
                self.current_decay_step += 1
                self.steps_since_last_decay = 0
                print(f"\n*** EPSILON DECAY ***")
                print(f"{decay_reason}")
                print(f"Epsilon: {old_eps:.4f} -> {self.adaptive_eps:.4f}")
                print(f"Decay step {self.current_decay_step}/{self.decay_steps}, Recent avg reward: {reward_mean:.4f}")
                print("*********************\n")
    
    def set_epsilon(self, new_eps):
        if self.action_method == "standard":
            old_eps = self.eps
            self.eps = new_eps
            print(f"Standard epsilon changed: {old_eps:.4f} -> {self.eps:.4f}")
        elif self.action_method == "adaptive":
            old_eps = self.adaptive_eps
            self.adaptive_eps = new_eps
            print(f"Adaptive epsilon manually set: {old_eps:.4f} -> {self.adaptive_eps:.4f}")
    
    def force_epsilon_decay(self):
        if self.action_method in ["adaptive", "fast"] and self.current_decay_step < self.decay_steps and self.adaptive_eps > self.min_eps:
            old_eps = self.adaptive_eps
            self.adaptive_eps = max(self.min_eps, self.adaptive_eps / self.decay_factor)
            self.current_decay_step += 1
            self.steps_since_last_decay = 0
            print(f"\n*** MANUAL EPSILON DECAY ***")
            print(f"Epsilon: {old_eps:.4f} -> {self.adaptive_eps:.4f}")
            print(f"Decay step {self.current_decay_step}/{self.decay_steps}")
            print("****************************\n")
            return True
        return False
    
    def get_epsilon_info(self):
        if self.action_method == "adaptive":
            return f"Method: Adaptive, eps: {self.adaptive_eps:.4f}, Decay step: {self.current_decay_step}/{self.decay_steps}"
        elif self.action_method == "fast":
            return f"Method: Fast, eps: {self.adaptive_eps:.4f}, alpha: {self.adaptive_alpha:.4f}, Replay: {len(self.replay_buffer)}"
        elif self.action_method == "minimal":
            return f"Method: Ultra-Minimal, eps: {self.minimal_eps} (fixed), alpha: {self.minimal_alpha} (fixed)"
        else:
            return f"Method: Standard, eps: {self.eps:.4f}"
     