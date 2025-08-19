void doTraining()
{
    Serial.println("Starting Advanced Q-Learning Training...");
    lcd.clear();
    lcd.print("Advanced Training");
    delay(1000);
    
    // Initialize log files
    initializeLogFiles();
    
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
        
        // Log Q-table snapshot at beginning of episode
        logQTableSnapshot(episode + 1);
        
        while (state != goal && episode_steps < 50) { // Max 50 steps per episode
            total_steps++;
            episode_steps++;
            
            // Select action using chosen exploration method
            int action = selectAction(state, exploration_method, episode + 1, episode_steps);
            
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
            
            // Log training step
            logTrainingStep(episode + 1, episode_steps, state, action, next_state, 
                          reward, Q[state][action], td_error, exploration_method, 
                          epsilon, cumulative_regret);
            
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
        
        // Log episode statistics
        logEpisodeStats(episode + 1, total_steps, episode_steps, episode_reward, 
                       reached_goal, epsilon, cumulative_regret);
        
        // Show statistics every 5 episodes
        if ((episode + 1) % 5 == 0) {
            showExplorationStats();
        }
    }
    
    // Log final Q-table snapshot
    logQTableSnapshot(21); // Final snapshot
    
    Serial.println("\n=== TRAINING COMPLETED ===");
    showExplorationStats();
    showVisitCounts();
    showQTable();
    
    // Close log files
    closeLogFiles();
    
    // List all created log files
    listLogFiles();
    
    lcd.clear();
    lcd.print("Training Done!");
    lcd.setCursor(0, 1);
    lcd.print("Success: ");
    lcd.print(successful_episodes);
    delay(3000);
    
    // Show option to export logs
    lcd.clear();
    lcd.print("Export logs?");
    lcd.setCursor(0, 1);
    lcd.print("Send any serial#include <ESP32Servo.h> // ESP32Servo by Kevin Harrington, John K. Bennet
#include <Wire.h>
#include <LiquidCrystal_I2C.h> // Adafruit LiquidCrystal by Adafruit
#include <NewPing.h>           // NewPing by Tim Eckel
#include <WiFi.h>
#include <ArduinoOTA.h>
#include <EEPROM.h>
#include <ESPmDNS.h>
#include <math.h>
#include <SPIFFS.h>           // File system for logging
#include <FS.h>               // File operations
#include <time.h>             // Timestamp functionality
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

// Logging variables
String session_id = "";         // Unique session identifier
File training_log;              // Training log file handle
File q_table_log;              // Q-table evolution log
File stats_log;                // Statistics log file
File action_log;               // Detailed action log
bool logging_enabled = true;    // Enable/disable logging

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

// Initialize SPIFFS file system for logging
bool initializeFileSystem()
{
    if (!SPIFFS.begin(true)) {
        Serial.println("SPIFFS Mount Failed");
        lcd.clear();
        lcd.print("FS Mount Failed");
        delay(2000);
        return false;
    }
    
    Serial.println("SPIFFS Mounted Successfully");
    
    // Create session ID based on current time (simplified)
    session_id = "session_" + String(millis());
    
    // Create log directory structure
    Serial.print("Session ID: ");
    Serial.println(session_id);
    
    return true;
}

// Create timestamped log entry
String getTimestamp()
{
    return String(millis());
}

// Initialize all log files
void initializeLogFiles()
{
    if (!logging_enabled) return;
    
    String base_path = "/" + session_id;
    
    // Training log - records each episode and step details
    String training_path = base_path + "_training.csv";
    training_log = SPIFFS.open(training_path, "w");
    if (training_log) {
        training_log.println("timestamp,episode,step,state,action,next_state,reward,q_value,td_error,exploration_method,epsilon,regret");
        training_log.flush();
        Serial.println("Training log initialized: " + training_path);
    }
    
    // Q-table evolution log - snapshots of Q-table
    String qtable_path = base_path + "_qtable.csv";
    q_table_log = SPIFFS.open(qtable_path, "w");
    if (q_table_log) {
        q_table_log.print("timestamp,episode");
        for (int s = 0; s < 16; s++) {
            for (int a = 0; a < 4; a++) {
                q_table_log.print(",Q[" + String(s) + "][" + String(a) + "]");
            }
        }
        q_table_log.println();
        q_table_log.flush();
        Serial.println("Q-table log initialized: " + qtable_path);
    }
    
    // Statistics log - episode-level statistics
    String stats_path = base_path + "_stats.csv";
    stats_log = SPIFFS.open(stats_path, "w");
    if (stats_log) {
        stats_log.println("timestamp,episode,total_steps,episode_steps,episode_reward,reached_goal,epsilon,cumulative_regret,avg_regret,success_rate");
        stats_log.flush();
        Serial.println("Statistics log initialized: " + stats_path);
    }
    
    // Action log - detailed action selection process
    String action_path = base_path + "_actions.csv";
    action_log = SPIFFS.open(action_path, "w");
    if (action_log) {
        action_log.println("timestamp,episode,step,state,exploration_method,valid_actions,q_values,visit_counts,selected_action,action_type,exploration_value");
        action_log.flush();
        Serial.println("Action log initialized: " + action_path);
    }
}

// Log training step details
void logTrainingStep(int episode, int step, int state, int action, int next_state, 
                    float reward, float q_value, float td_error, int exploration_method, 
                    float epsilon, float regret)
{
    if (!logging_enabled || !training_log) return;
    
    training_log.print(getTimestamp());
    training_log.print(",");
    training_log.print(episode);
    training_log.print(",");
    training_log.print(step);
    training_log.print(",");
    training_log.print(state);
    training_log.print(",");
    training_log.print(action);
    training_log.print(",");
    training_log.print(next_state);
    training_log.print(",");
    training_log.print(reward);
    training_log.print(",");
    training_log.print(q_value);
    training_log.print(",");
    training_log.print(td_error);
    training_log.print(",");
    training_log.print(exploration_method);
    training_log.print(",");
    training_log.print(epsilon);
    training_log.print(",");
    training_log.println(regret);
    training_log.flush();
}

// Log Q-table snapshot
void logQTableSnapshot(int episode)
{
    if (!logging_enabled || !q_table_log) return;
    
    q_table_log.print(getTimestamp());
    q_table_log.print(",");
    q_table_log.print(episode);
    
    for (int s = 0; s < 16; s++) {
        for (int a = 0; a < 4; a++) {
            q_table_log.print(",");
            q_table_log.print(Q[s][a]);
        }
    }
    q_table_log.println();
    q_table_log.flush();
}

// Log episode statistics
void logEpisodeStats(int episode, int total_steps, int episode_steps, float episode_reward, 
                    bool reached_goal, float epsilon, float cumulative_regret)
{
    if (!logging_enabled || !stats_log) return;
    
    float avg_regret = total_steps > 0 ? cumulative_regret / total_steps : 0;
    float success_rate = episode > 0 ? (float)successful_episodes / episode : 0;
    
    stats_log.print(getTimestamp());
    stats_log.print(",");
    stats_log.print(episode);
    stats_log.print(",");
    stats_log.print(total_steps);
    stats_log.print(",");
    stats_log.print(episode_steps);
    stats_log.print(",");
    stats_log.print(episode_reward);
    stats_log.print(",");
    stats_log.print(reached_goal ? 1 : 0);
    stats_log.print(",");
    stats_log.print(epsilon);
    stats_log.print(",");
    stats_log.print(cumulative_regret);
    stats_log.print(",");
    stats_log.print(avg_regret);
    stats_log.print(",");
    stats_log.println(success_rate);
    stats_log.flush();
}

// Log detailed action selection process
void logActionSelection(int episode, int step, int state, int exploration_method, 
                       int selected_action, String action_type, float exploration_value)
{
    if (!logging_enabled || !action_log) return;
    
    action_log.print(getTimestamp());
    action_log.print(",");
    action_log.print(episode);
    action_log.print(",");
    action_log.print(step);
    action_log.print(",");
    action_log.print(state);
    action_log.print(",");
    action_log.print(exploration_method);
    action_log.print(",");
    
    // Valid actions for this state
    action_log.print("\"[");
    for (int i = 0; i < 3; i++) {
        action_log.print(pos[state][i]);
        if (i < 2) action_log.print(",");
    }
    action_log.print("]\"");
    action_log.print(",");
    
    // Q-values for valid actions
    action_log.print("\"[");
    for (int i = 0; i < 3; i++) {
        int action = pos[state][i];
        action_log.print(Q[state][action]);
        if (i < 2) action_log.print(",");
    }
    action_log.print("]\"");
    action_log.print(",");
    
    // Visit counts for valid actions
    action_log.print("\"[");
    for (int i = 0; i < 3; i++) {
        int action = pos[state][i];
        action_log.print(N[state][action]);
        if (i < 2) action_log.print(",");
    }
    action_log.print("]\"");
    action_log.print(",");
    
    action_log.print(selected_action);
    action_log.print(",");
    action_log.print(action_type);
    action_log.print(",");
    action_log.println(exploration_value);
    action_log.flush();
}

// Close all log files
void closeLogFiles()
{
    if (training_log) {
        training_log.close();
        Serial.println("Training log closed");
    }
    if (q_table_log) {
        q_table_log.close();
        Serial.println("Q-table log closed");
    }
    if (stats_log) {
        stats_log.close();
        Serial.println("Statistics log closed");
    }
    if (action_log) {
        action_log.close();
        Serial.println("Action log closed");
    }
}

// List all log files
void listLogFiles()
{
    Serial.println("\n=== LOG FILES ===");
    File root = SPIFFS.open("/");
    File file = root.openNextFile();
    
    while (file) {
        Serial.print("File: ");
        Serial.print(file.name());
        Serial.print(" (");
        Serial.print(file.size());
        Serial.println(" bytes)");
        file = root.openNextFile();
    }
    Serial.println("=================\n");
}

// Export logs to Serial (for copying to computer)
void exportLogsToSerial()
{
    Serial.println("\n=== EXPORTING LOGS TO SERIAL ===");
    
    File root = SPIFFS.open("/");
    File file = root.openNextFile();
    
    while (file) {
        if (String(file.name()).indexOf(session_id) >= 0) {
            Serial.println("\n--- " + String(file.name()) + " ---");
            while (file.available()) {
                Serial.write(file.read());
            }
            Serial.println("\n--- END " + String(file.name()) + " ---");
        }
        file = root.openNextFile();
    }
    Serial.println("\n=== EXPORT COMPLETE ===\n");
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
int selectActionEpsilonGreedy(int current_state, int episode, int step)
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
        
        // Log action selection
        logActionSelection(episode, step, current_state, 1, action, "EXPLORE", current_epsilon);
        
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
        
        // Log action selection
        logActionSelection(episode, step, current_state, 1, best_action, "EXPLOIT", best_q);
        
        return best_action;
    }
}

// METHOD 2: UCB-Style Exploration Function Based on Q(s,a) + Exploration Bonus
int selectActionExplorationFunction(int current_state, int episode, int step)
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
    
    // Log action selection
    logActionSelection(episode, step, current_state, 2, best_action, "UCB_EXPLORE", best_value);
    
    return best_action;
}

// Combined action selection strategy
int selectAction(int current_state, int exploration_method, int episode, int step)
{
    if (exploration_method == 1) {
        return selectActionEpsilonGreedy(current_state, episode, step);
    } else {
        return selectActionExplorationFunction(current_state, episode, step);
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
    
    // Show option to export logs
    lcd.clear();
    lcd.print("Export logs?");
    lcd.setCursor(0, 1);
    lcd.print("Send any serial");
    
    // Wait for user input to export logs
    Serial.println("\n=== LOG EXPORT OPTION ===");
    Serial.println("Send any character to export all logs to Serial Monitor");
    Serial.println("Or wait 10 seconds to continue...");
    
    unsigned long wait_start = millis();
    while (millis() - wait_start < 10000) { // Wait 10 seconds
        if (Serial.available()) {
            Serial.read(); // Clear buffer
            exportLogsToSerial();
            break;
        }
        delay(100);
    }
    
    training_complete = true;
}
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

    // Initialize file system for logging
    if (!initializeFileSystem()) {
        logging_enabled = false;
        Serial.println("Logging disabled due to filesystem error");
    }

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

    // Show logging status
    lcd.clear();
    lcd.print("Logging: ");
    lcd.print(logging_enabled ? "ON" : "OFF");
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
    
    // Show filesystem info
    if (logging_enabled) {
        size_t total_bytes = SPIFFS.totalBytes();
        size_t used_bytes = SPIFFS.usedBytes();
        Serial.println("\n=== FILESYSTEM INFO ===");
        Serial.print("Total space: ");
        Serial.print(total_bytes);
        Serial.println(" bytes");
        Serial.print("Used space: ");
        Serial.print(used_bytes);
        Serial.println(" bytes");
        Serial.print("Free space: ");
        Serial.print(total_bytes - used_bytes);
        Serial.println(" bytes");
        Serial.println("=======================\n");
        
        lcd.clear();
        lcd.print("FS: ");
        lcd.print((total_bytes - used_bytes) / 1024);
        lcd.print("KB free");
        delay(2000);
    }
    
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
    
    // Check for serial commands
    if (Serial.available()) {
        String command = Serial.readString();
        command.trim();
        
        if (command == "export") {
            Serial.println("Exporting logs...");
            exportLogsToSerial();
        }
        else if (command == "list") {
            listLogFiles();
        }
        else if (command == "stats") {
            showExplorationStats();
            showVisitCounts();
            showQTable();
        }
        else if (command == "delete") {
            Serial.println("Deleting all log files...");
            File root = SPIFFS.open("/");
            File file = root.openNextFile();
            while (file) {
                String filename = file.name();
                file.close();
                if (filename.indexOf(session_id) >= 0) {
                    SPIFFS.remove(filename);
                    Serial.println("Deleted: " + filename);
                }
                file = root.openNextFile();
            }
            Serial.println("All session log files deleted");
        }
        else if (command == "help") {
            Serial.println("\n=== AVAILABLE COMMANDS ===");
            Serial.println("export  - Export all logs to Serial");
            Serial.println("list    - List all log files");
            Serial.println("stats   - Show current statistics");
            Serial.println("delete  - Delete all log files");
            Serial.println("help    - Show this help");
            Serial.println("==========================\n");
        }
        else {
            Serial.println("Unknown command. Type 'help' for available commands.");
        }
    }
    
    // Execute learned behavior
    doLearnedBehavior();
    
    // Wait before next execution
    delay(5000);
}