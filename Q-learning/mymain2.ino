#include <ESP32Servo.h> // ESP32Servo by Kevin Harrington, John K. Bennet
#include <Wire.h>
#include <LiquidCrystal_I2C.h> // Adafruit LiquidCrystal by Adafruit
#include <NewPing.h>           // NewPing by Tim Eckel
#include <WiFi.h>
#include <ArduinoOTA.h>
#include <EEPROM.h>
#include <ESPmDNS.h>
#include <math.h>
// All other libraries are included in ESP32 Dev Module by Espressif Systems

// EEPROM settings
#define EEPROM_SIZE 1    // 1 byte to store robot number (1-8)
#define ROBOT_NUM_ADDR 0 // EEPROM address for robot number

// Base names for AP and OTA
const char *base_ssid = "ESP32-AP-";
const char *base_ota_hostname = "ESP32-OTA-";
const char *ap_password = "12345678"; // Common password for all APs

// Pin definitions
const int triggerPin = 5;
const int echoPin = 17;
const int control_servo_down = 32;
const int control_servo_up = 33;
#define MAX_DISTANCE 200 // Maximum distance to check in cm

// Objects
LiquidCrystal_I2C lcd(0x27, 16, 2);
Servo servodown;
Servo servoup;
NewPing sonar(triggerPin, echoPin, MAX_DISTANCE); // NewPing instance

// Global variables for dynamic AP and OTA names
char ssid[32];
char ota_hostname[32];
uint8_t robot_number = 0;

// FreeRTOS task handle for OTA
TaskHandle_t otaTaskHandle = NULL;

// Q-Learning variables
float Q[16][4] = {0}; // Q-table: 16 states, 4 actions
int N[16][4] = {0};   // Visit count table for exploration function
float R[16][4] = {    // Reward matrix
    { 0, -1,  0, -1}, // State 0: servos at highest position
    {-1, -1,  0,  0}, // State 1
    {-1, -1,  0,  0}, // State 2
    {-1, -1, -1,  0}, // State 3
    { 0,  0,  0, -1}, // State 4
    {-1,  0,  0,  0}, // State 5
    {-1,  0,  0,  0}, // State 6
    {-1,  0, -1,  0}, // State 7
    { 0,  0,  0, -1}, // State 8
    {-1,  0,  0,  0}, // State 9
    {-1,  0,  0,  0}, // State 10
    {-1,  0, -1,  0}, // State 11
    {-1,  0,  0, -1}, // State 12
    {-1, -1,  0,  0}, // State 13
    {-1, -1, 1000, 0}, // State 14: high reward for reaching near goal
    {-1,  0, -1,  0}  // State 15: goal state
};

// Valid actions for each state (3 possible actions per state)
int pos[16][3] = {
    {0,2,0}, {2,3,2}, {2,3,3}, {3,3,3},
    {0,1,2}, {2,3,3}, {2,3,3}, {3,3,3},
    {0,1,2}, {2,3,3}, {2,3,3}, {3,3,3},
    {1,2,1}, {2,3,3}, {2,3,3}, {1,3,3}
};

// Q-Learning parameters
float gamma = 0.8;              // Discount factor
float alpha = 0.1;              // Learning rate
int state = 0;                  // Current state
int goal = 15;                  // Goal state
int ang_down = 0;               // Servo down angle
int ang_up = 180;               // Servo up angle
float d_ant = 0;                // Previous distance
bool training_complete = false;

// Exploration parameters
float epsilon = 0.3;            // Initial exploration probability
float epsilon_min = 0.01;       // Minimum exploration probability
float epsilon_decay = 0.995;    // Epsilon decay rate
float exploration_bonus = 2.0;  // Exploration bonus coefficient
int total_steps = 0;            // Total training steps for regret tracking
int successful_episodes = 0;    // Count of successful episodes
float cumulative_regret = 0.0;  // Track cumulative regret

void saveRobotNumber(uint8_t number)
{
    EEPROM.write(ROBOT_NUM_ADDR, number);
    EEPROM.commit();
    Serial.print("Saved robot number: ");
    Serial.println(number);
}

uint8_t readRobotNumber()
{
    uint8_t number = EEPROM.read(ROBOT_NUM_ADDR);
    if (number < 1 || number > 8)
    {
        Serial.println("Invalid or uninitialized robot number. Please set number (1-8).");
        lcd.clear();
        lcd.print("Set Robot Num: 1-8");
        while (!Serial.available())
        {
            delay(100); // Wait for Serial input
        }
        number = Serial.parseInt();
        if (number >= 1 && number <= 8)
        {
            saveRobotNumber(number);
            lcd.clear();
            lcd.print("Robot Num Set: ");
            lcd.print(number);
            delay(2000);
        }
        else
        {
            Serial.println("Invalid input. Defaulting to robot number 1.");
            number = 1;
            saveRobotNumber(number);
        }
    }
    return number;
}

void setup_ap()
{
    WiFi.mode(WIFI_AP);
    WiFi.softAP(ssid, ap_password);
    Serial.println("AP Started");
    Serial.print("AP SSID: ");
    Serial.println(ssid);
    Serial.print("IP Address: ");
    Serial.println(WiFi.softAPIP());
}

void setup_ota()
{
    ArduinoOTA.setHostname(ota_hostname);
    // ArduinoOTA.setPassword("admin"); // Optional: Set OTA password
    ArduinoOTA.onStart([]()
                       {
        Serial.println("OTA Start");
        lcd.clear();
        lcd.print("OTA Update Start"); });
    ArduinoOTA.onEnd([]()
                     {
        Serial.println("\nOTA End");
        lcd.clear();
        lcd.print("OTA Update Done"); });
    ArduinoOTA.onProgress([](unsigned int progress, unsigned int total)
                          {
        Serial.printf("Progress: %u%%\r", (progress / (total / 100)));
        lcd.clear();
        lcd.print("OTA Progress: ");
        lcd.setCursor(0, 1);
        lcd.print((progress / (total / 100)));
        lcd.print("%"); });
    ArduinoOTA.onError([](ota_error_t error)
                       {
        Serial.printf("Error[%u]: ", error);
        lcd.clear();
        lcd.print("OTA Error");
        if (error == OTA_AUTH_ERROR) Serial.println("Auth Failed");
        else if (error == OTA_CONNECT_ERROR) Serial.println("Connect Failed");
        else if (error == OTA_RECEIVE_ERROR) Serial.println("Receive Failed");
        else if (error == OTA_END_ERROR) Serial.println("End Failed"); });
    ArduinoOTA.begin();
    Serial.println("OTA Ready");
    Serial.print("OTA Hostname: ");
    Serial.println(ota_hostname);
}

// OTA task to run asynchronously
void otaTask(void *parameter)
{
    for (;;)
    {
        ArduinoOTA.handle();                 // Handle OTA updates
        vTaskDelay(10 / portTICK_PERIOD_MS); // Yield for 10ms
    }
}

float getDistance()
{
    float distance = sonar.ping_cm(); // Get distance in cm
    if (distance == 0)
    {
        Serial.println("Warning: No echo received from SRF module.");
        return -1;
    }
    Serial.print("Distance: ");
    Serial.print(distance);
    Serial.println(" cm");
    return distance;
}

void healthCheck()
{
    // 1. Print Health Check on LCD
    lcd.clear();
    lcd.print("Health Check Start");
    delay(1000);

    // 2. Get distance and print it
    float distance = getDistance();
    lcd.clear();
    if (distance < 0)
    {
        lcd.print("SRF Error!");
    }
    else
    {
        lcd.print("Dist: ");
        lcd.print(distance);
        lcd.print(" cm");
    }
    delay(500);

    servodown.write(90);
    servoup.write(90);
    delay(1000);
    // 3. Move servos back to initial position
    servodown.write(0);
    servoup.write(180);
    lcd.clear();
    lcd.print("Servos Reset");
    delay(1000);

    // 4. Print completion message
    lcd.clear();
    lcd.print("Health Check Done");
    delay(1500);
    lcd.clear();
}

void moveServoSmooth(Servo &servo, int from, int to, int stepDelay = 10)
{
    if (from < to)
    {
        for (int a = from; a <= to; a += 2)
        {
            servo.write(a);
            delay(stepDelay);
        }
    }
    else
    {
        for (int a = from; a >= to; a -= 2)
        {
            servo.write(a);
            delay(stepDelay);
        }
    }
}

void showQTable()
{
    Serial.println("Q-Table:");
    for (int i = 0; i < 16; i++)
    {
        Serial.print("State ");
        Serial.print(i);
        Serial.print(": ");
        for (int j = 0; j < 4; j++)
        {
            Serial.print(Q[i][j]);
            Serial.print("  ");
        }
        Serial.println();
    }
}

void showVisitCounts()
{
    Serial.println("Visit Count Table N(s,a):");
    for (int i = 0; i < 16; i++)
    {
        Serial.print("State ");
        Serial.print(i);
        Serial.print(": ");
        for (int j = 0; j < 4; j++)
        {
            Serial.print(N[i][j]);
            Serial.print("  ");
        }
        Serial.println();
    }
}

void showExplorationStats()
{
    Serial.println("=== Exploration Statistics ===");
    Serial.print("Current Epsilon: ");
    Serial.println(epsilon);
    Serial.print("Total Steps: ");
    Serial.println(total_steps);
    Serial.print("Successful Episodes: ");
    Serial.println(successful_episodes);
    Serial.print("Cumulative Regret: ");
    Serial.println(cumulative_regret);
    Serial.print("Average Regret per Step: ");
    Serial.println(total_steps > 0 ? cumulative_regret / total_steps : 0);
    Serial.println("============================");
}

void updateServoPositions(int action)
{
    int ang_down_old = ang_down;
    int ang_up_old = ang_up;
    
    // Actions: 0=servo_down down, 1=servo_down up, 2=servo_up down, 3=servo_up up
    if (action == 0) {        // servo down moves down
        ang_down += 45;
        if (ang_down > 180) ang_down = 180;
    } 
    else if (action == 1) {   // servo down moves up
        ang_down -= 45;
        if (ang_down < 0) ang_down = 0;
    } 
    else if (action == 2) {   // servo up moves down
        ang_up -= 45;
        if (ang_up < 0) ang_up = 0;
    } 
    else if (action == 3) {   // servo up moves up
        ang_up += 45;
        if (ang_up > 180) ang_up = 180;
    }
    
    // Move servos smoothly
    moveServoSmooth(servodown, ang_down_old, ang_down, 5);
    moveServoSmooth(servoup, ang_up_old, ang_up, 5);
}

int getStateFromAngles()
{
    // Convert servo angles to state (0-15)
    // This is a simplified state representation
    int servo_down_state = ang_down / 45; // 0-4
    int servo_up_state = ang_up / 45;     // 0-4
    
    // Limit to valid ranges
    if (servo_down_state > 3) servo_down_state = 3;
    if (servo_up_state > 3) servo_up_state = 3;
    
    return servo_down_state * 4 + servo_up_state;
}

// METHOD 1: Epsilon-Greedy with Regret-Based Decay
int selectActionEpsilonGreedy(int current_state)
{
    // Calculate regret-based epsilon decay
    float regret_factor = 1.0;
    if (total_steps > 0) {
        float avg_regret = cumulative_regret / total_steps;
        // If regret is decreasing (learning is effective), reduce exploration
        regret_factor = max(0.1, 1.0 - (successful_episodes / 10.0));
    }
    
    float current_epsilon = max(epsilon_min, epsilon * regret_factor);
    
    // Random number between 0 and 1
    float rand_val = random(1000) / 1000.0;
    
    if (rand_val < current_epsilon) {
        // EXPLORE: Random valid action
        int valid_action_idx = random(3);
        int action = pos[current_state][valid_action_idx];
        
        Serial.print("EXPLORE (ε=");
        Serial.print(current_epsilon);
        Serial.print(") - Action: ");
        Serial.println(action);
        
        return action;
    } else {
        // EXPLOIT: Best Q-value action
        float best_q = -1000;
        int best_action = pos[current_state][0]; // Default to first valid action
        
        for (int i = 0; i < 3; i++) {
            int action = pos[current_state][i];
            if (Q[current_state][action] > best_q) {
                best_q = Q[current_state][action];
                best_action = action;
            }
        }
        
        Serial.print("EXPLOIT - Best Q: ");
        Serial.print(best_q);
        Serial.print(", Action: ");
        Serial.println(best_action);
        
        return best_action;
    }
}

// METHOD 2: UCB-Style Exploration Function Based on Q(s,a) + Exploration Bonus
int selectActionExplorationFunction(int current_state)
{
    float best_value = -1000;
    int best_action = pos[current_state][0]; // Default to first valid action
    
    // Calculate total visits to current state for confidence interval
    int total_state_visits = 0;
    for (int i = 0; i < 4; i++) {
        total_state_visits += N[current_state][i];
    }
    
    Serial.print("State ");
    Serial.print(current_state);
    Serial.println(" - Exploration Function Values:");
    
    for (int i = 0; i < 3; i++) {
        int action = pos[current_state][i];
        
        // Q-value component
        float q_value = Q[current_state][action];
        
        // Exploration bonus: bonus = c * sqrt(log(total_visits) / N(s,a))
        float exploration_component = 0;
        if (N[current_state][action] > 0 && total_state_visits > 0) {
            exploration_component = exploration_bonus * 
                sqrt(log(total_state_visits + 1) / (N[current_state][action] + 1));
        } else {
            // High bonus for unvisited actions
            exploration_component = exploration_bonus * 10.0;
        }
        
        // Combined exploration function value
        float exploration_value = q_value + exploration_component;
        
        Serial.print("  Action ");
        Serial.print(action);
        Serial.print(": Q=");
        Serial.print(q_value);
        Serial.print(", Bonus=");
        Serial.print(exploration_component);
        Serial.print(", Total=");
        Serial.println(exploration_value);
        
        if (exploration_value > best_value) {
            best_value = exploration_value;
            best_action = action;
        }
    }
    
    Serial.print("EXPLORATION FUNCTION - Selected Action: ");
    Serial.print(best_action);
    Serial.print(" (Value: ");
    Serial.print(best_value);
    Serial.println(")");
    
    return best_action;
}

// Combined action selection strategy
int selectAction(int current_state, int exploration_method)
{
    if (exploration_method == 1) {
        return selectActionEpsilonGreedy(current_state);
    } else {
        return selectActionExplorationFunction(current_state);
    }
}

void updateRegret(float obtained_reward, float optimal_reward)
{
    float instantaneous_regret = optimal_reward - obtained_reward;
    cumulative_regret += max(0.0, instantaneous_regret); // Only positive regret
    
    Serial.print("Instantaneous Regret: ");
    Serial.print(instantaneous_regret);
    Serial.print(", Cumulative: ");
    Serial.println(cumulative_regret);
}

void doTraining()
{
    Serial.println("Starting Advanced Q-Learning Training...");
    lcd.clear();
    lcd.print("Advanced Training");
    delay(1000);
    
    // Get initial distance average
    float d_prom = 0;
    for (int i = 0; i < 10; i++) {
        float dist = getDistance();
        if (dist > 0) d_prom += dist;
        delay(100);
    }
    d_ant = d_prom / 10;
    Serial.print("Initial distance: ");
    Serial.println(d_ant);
    
    // Training episodes with alternating exploration methods
    for (int episode = 0; episode < 20; episode++) {
        Serial.println("\n========================================");
        Serial.print("EPISODE: ");
        Serial.print(episode + 1);
        
        // Alternate exploration methods
        int exploration_method = (episode % 2) + 1; // 1 or 2
        Serial.print(" - Method: ");
        Serial.println(exploration_method == 1 ? "Epsilon-Greedy" : "Exploration Function");
        
        lcd.clear();
        lcd.print("Ep: ");
        lcd.print(episode + 1);
        lcd.setCursor(0, 1);
        lcd.print(exploration_method == 1 ? "E-Greedy" : "ExpFunc");
        
        // Reset to initial state
        state = 0;
        ang_down = 0;
        ang_up = 180;
        servodown.write(ang_down);
        servoup.write(ang_up);
        delay(1000);
        
        int episode_steps = 0;
        float episode_reward = 0;
        bool reached_goal = false;
        
        while (state != goal && episode_steps < 50) { // Max 50 steps per episode
            total_steps++;
            episode_steps++;
            
            // Select action using chosen exploration method
            int action = selectAction(state, exploration_method);
            
            // Update visit count
            N[state][action]++;
            
            Serial.print("Step ");
            Serial.print(episode_steps);
            Serial.print(" - State: ");
            Serial.print(state);
            Serial.print(", Action: ");
            Serial.print(action);
            
            // Update servo positions based on action
            updateServoPositions(action);
            
            // Calculate next state
            int next_state = getStateFromAngles();
            
            // Measure distance and calculate reward
            float reward = R[state][action]; // Base reward
            float d_new = getDistance();
            
            if (d_new > 0) {
                float diff = d_new - d_ant;
                
                if (diff >= 1.5) { // Movement threshold
                    float movement_bonus = map(constrain(diff, 1, 4), 1, 4, 5, 10);
                    reward += movement_bonus;
                    Serial.print(", Movement: ");
                    Serial.print(diff);
                    Serial.print("cm, Bonus: ");
                    Serial.print(movement_bonus);
                }
                d_ant = d_new;
            }
            
            episode_reward += reward;
            
            // Calculate optimal reward for regret (simplified)
            float optimal_reward = 10.0; // Assume optimal action gives 10 reward
            updateRegret(reward, optimal_reward);
            
            // Update Q-table using Bellman equation with learning rate
            float max_q = -1000;
            for (int i = 0; i < 4; i++) {
                if (Q[next_state][i] > max_q) {
                    max_q = Q[next_state][i];
                }
            }
            
            float td_target = reward + gamma * max_q;
            float td_error = td_target - Q[state][action];
            Q[state][action] = Q[state][action] + alpha * td_error;
            
            Serial.print(", Reward: ");
            Serial.print(reward);
            Serial.print(", Q: ");
            Serial.print(Q[state][action]);
            Serial.print(", TD_Error: ");
            Serial.println(td_error);
            
            state = next_state;
            
            if (state >= 15) {
                reached_goal = true;
                successful_episodes++;
                break;
            }
        }
        
        // Update epsilon decay based on success
        if (reached_goal) {
            epsilon = max(epsilon_min, epsilon * epsilon_decay);
        }
        
        Serial.print("Episode ");
        Serial.print(episode + 1);
        Serial.print(reached_goal ? " SUCCESSFUL" : " FAILED");
        Serial.print(" - Steps: ");
        Serial.print(episode_steps);
        Serial.print(", Total Reward: ");
        Serial.println(episode_reward);
        
        // Show statistics every 5 episodes
        if ((episode + 1) % 5 == 0) {
            showExplorationStats();
        }
    }
    
    Serial.println("\n=== TRAINING COMPLETED ===");
    showExplorationStats();
    showVisitCounts();
    showQTable();
    
    lcd.clear();
    lcd.print("Training Done!");
    lcd.setCursor(0, 1);
    lcd.print("Success: ");
    lcd.print(successful_episodes);
    delay(3000);
    
    training_complete = true;
}

void doLearnedBehavior()
{
    if (!training_complete) {
        Serial.println("Training not completed yet!");
        lcd.clear();
        lcd.print("No Training Data");
        delay(2000);
        return;
    }
    
    Serial.println("Executing learned behavior (Pure Exploitation)...");
    lcd.clear();
    lcd.print("Learned Behavior");
    delay(1000);
    
    // Reset to initial state
    state = 0;
    ang_down = 0;
    ang_up = 180;
    servodown.write(ang_down);
    servoup.write(ang_up);
    delay(1000);
    
    int execution_steps = 0;
    
    while (state != goal && execution_steps < 30) {
        execution_steps++;
        
        // Pure exploitation: choose best Q-value action
        float best_q = -1000;
        int best_action = pos[state][0]; // Default to first valid action
        
        for (int i = 0; i < 3; i++) {
            int action = pos[state][i];
            if (Q[state][action] > best_q) {
                best_q = Q[state][action];
                best_action = action;
            }
        }
        
        Serial.print("Execution Step ");
        Serial.print(execution_steps);
        Serial.print(" - State: ");
        Serial.print(state);
        Serial.print(", Best Action: ");
        Serial.print(best_action);
        Serial.print(", Q-value: ");
        Serial.println(best_q);
        
        // Execute best action
        updateServoPositions(best_action);
        
        // Update state
        state = getStateFromAngles();
        
        lcd.clear();
        lcd.print("Step: ");
        lcd.print(execution_steps);
        lcd.setCursor(0, 1);
        lcd.print("State: ");
        lcd.print(state);
        
        delay(1500);
        
        // Safety check
        if (state >= 15) break;
    }
    
    Serial.print("Execution completed in ");
    Serial.print(execution_steps);
    Serial.println(" steps!");
    
    lcd.clear();
    if (state >= goal) {
        lcd.print("Goal Reached!");
    } else {
        lcd.print("Goal Not Reached");
    }
    lcd.setCursor(0, 1);
    lcd.print("Steps: ");
    lcd.print(execution_steps);
    delay(3000);
}

void setup()
{
    Serial.begin(9600);
    delay(1000); // Give Serial Monitor time to connect

    // Initialize EEPROM
    EEPROM.begin(EEPROM_SIZE);

    // Read or set robot number
    robot_number = readRobotNumber();
    snprintf(ssid, sizeof(ssid), "%s%d", base_ssid, robot_number);
    snprintf(ota_hostname, sizeof(ota_hostname), "%s%d", base_ota_hostname, robot_number);

    // Initialize AP and OTA
    setup_ap();
    setup_ota();

    // Start OTA task
    xTaskCreatePinnedToCore(
        otaTask,        // Task function
        "OTATask",      // Task name
        4096,           // Stack size
        NULL,           // Task parameters
        1,              // Priority
        &otaTaskHandle, // Task handle
        1               // Run on core 1
    );

    // Initialize LCD
    lcd.init();
    lcd.backlight();
    lcd.clear();
    lcd.print("Advanced RL Robot");
    lcd.setCursor(0, 1);
    lcd.print("Setup");
    delay(1000);

    // Attach servos with min/max pulse widths
    servodown.attach(control_servo_down, 600, 2400);
    servoup.attach(control_servo_up, 600, 2400);

    // Set servos to initial position
    servodown.write(ang_down);
    servoup.write(ang_up);

    // Initialize random seed
    randomSeed(analogRead(A0));

    // Notify setup completion
    lcd.clear();
    lcd.print("Setup Completed");
    delay(2000);
    healthCheck();
    
    // Perform advanced training
    doTraining();
}

void loop()
{
    lcd.clear();
    lcd.print("Robot ");
    lcd.print(robot_number);
    lcd.setCursor(0, 1);
    lcd.print("Ready");
    delay(2000);
    
    // Execute learned behavior
    doLearnedBehavior();
    
    // Wait before next execution
    delay(5000);
}