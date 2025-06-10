#include <ESP32Servo.h> // ESP32Servo by Kevin Harrington, John K. Bennet
#include <Wire.h>
#include <LiquidCrystal_I2C.h> // Adafruit LiquidCrystal by Adafruit
#include <NewPing.h>           // NewPing by Tim Eckel
#include <WiFi.h>
#include <ArduinoOTA.h>
#include <EEPROM.h>
#include <ESPmDNS.h>
// All other libraries are included in ESP32 Dev Module by Espressif Systems

// === EEPROM SETTINGS ===
#define EEPROM_SIZE 2048  // Increased size for larger Q-table storage
#define ROBOT_NUM_ADDR 0  // EEPROM address for robot number
#define QTABLE_ADDR 8     // Starting address for Q-table in EEPROM

// === ENHANCED Q-LEARNING PARAMETERS ===
#define GRID_SIZE 5             // 5x5 grid instead of 3x3
#define NUM_STATES 25           // 5x5 = 25 states (0-24)
#define NUM_ACTIONS 8           // 8 possible directions (N, NE, E, SE, S, SW, W, NW)
#define LEARNING_RATE 0.7       // Alpha: slightly reduced for stability
#define DISCOUNT_FACTOR 0.95    // Gamma: importance of future rewards
#define EXPLORATION_RATE 0.25   // Epsilon: reduced for more exploitation
#define MAX_EPISODES 100        // Increased episodes for more learning
#define STEPS_PER_EPISODE 40    // Increased steps per episode
#define MIN_MOVEMENT 1.0        // Minimum distance change to consider movement (cm)
#define MEASUREMENT_DELAY 600   // Reduced delay for faster learning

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

// === ENHANCED Q-LEARNING VARIABLES ===
float qTable[NUM_STATES][NUM_ACTIONS];  // Q-learning table
int currentState = 12;                  // Start at center position (state 12 in 5x5 grid)
int episode = 0;                        // Current episode counter
int currentStep = 0;                    // Current step in episode
bool isLearning = false;                // Learning mode flag
bool hasLearnedBehavior = false;        // Flag to track if learning is complete
float totalReward = 0;                  // Cumulative reward tracker
float lastDistance = 0;                 // Last measured distance
unsigned long lastActionTime = 0;       // Time of last action
bool systemReady = false;               // System initialization flag

// Robot operation modes
enum RobotMode {
  MODE_IDLE,
  MODE_LEARNING,
  MODE_DEMONSTRATION,
  MODE_HEALTH_CHECK
};
RobotMode currentMode = MODE_IDLE;

// Enhanced State to servo position mapping (5x5 grid)
// State layout:
//  0  1  2  3  4
//  5  6  7  8  9
// 10 11 12 13 14
// 15 16 17 18 19
// 20 21 22 23 24

// Servo positions for 5x5 grid (more granular control)
int servoDownPositions[NUM_STATES] = {
    0,  22, 45, 67, 90,    // Row 0: states 0-4
    0,  22, 45, 67, 90,    // Row 1: states 5-9
    0,  22, 45, 67, 90,    // Row 2: states 10-14
    0,  22, 45, 67, 90,    // Row 3: states 15-19
    0,  22, 45, 67, 90     // Row 4: states 20-24
};

int servoUpPositions[NUM_STATES] = {
    150, 150, 150, 150, 150,  // Row 0: states 0-4 (highest position)
    127, 127, 127, 127, 127,  // Row 1: states 5-9
    104, 104, 104, 104, 104,  // Row 2: states 10-14 (middle position)
    81,  81,  81,  81,  81,   // Row 3: states 15-19
    58,  58,  58,  58,  58    // Row 4: states 20-24 (lowest position)
};

// Action definitions for 8-directional movement
enum ActionType {
    ACTION_NORTH = 0,     // Move up
    ACTION_NORTHEAST = 1, // Move up-right
    ACTION_EAST = 2,      // Move right
    ACTION_SOUTHEAST = 3, // Move down-right
    ACTION_SOUTH = 4,     // Move down
    ACTION_SOUTHWEST = 5, // Move down-left
    ACTION_WEST = 6,      // Move left
    ACTION_NORTHWEST = 7  // Move up-left
};

// Enhanced action to state transition mapping for 5x5 grid
int getNextStateFromAction(int currentState, int action) {
    int row = currentState / GRID_SIZE;
    int col = currentState % GRID_SIZE;
    int newRow = row;
    int newCol = col;
    
    switch(action) {
        case ACTION_NORTH:
            newRow = row - 1;
            break;
        case ACTION_NORTHEAST:
            newRow = row - 1;
            newCol = col + 1;
            break;
        case ACTION_EAST:
            newCol = col + 1;
            break;
        case ACTION_SOUTHEAST:
            newRow = row + 1;
            newCol = col + 1;
            break;
        case ACTION_SOUTH:
            newRow = row + 1;
            break;
        case ACTION_SOUTHWEST:
            newRow = row + 1;
            newCol = col - 1;
            break;
        case ACTION_WEST:
            newCol = col - 1;
            break;
        case ACTION_NORTHWEST:
            newRow = row - 1;
            newCol = col - 1;
            break;
    }
    
    // Check bounds
    if (newRow < 0 || newRow >= GRID_SIZE || newCol < 0 || newCol >= GRID_SIZE) {
        return -1; // Invalid move
    }
    
    return newRow * GRID_SIZE + newCol;
}

// Get valid actions from current state
int getValidActions(int state, int validActions[]) {
    int count = 0;
    for (int action = 0; action < NUM_ACTIONS; action++) {
        if (getNextStateFromAction(state, action) != -1) {
            validActions[count++] = action;
        }
    }
    return count;
}

// FreeRTOS task handle for OTA
TaskHandle_t otaTaskHandle = NULL;

// === EEPROM FUNCTIONS ===
void saveRobotNumber(uint8_t number) {
    EEPROM.write(ROBOT_NUM_ADDR, number);
    EEPROM.commit();
    Serial.print("Saved robot number: ");
    Serial.println(number);
}

uint8_t readRobotNumber() {
    uint8_t number = EEPROM.read(ROBOT_NUM_ADDR);
    if (number < 1 || number > 8) {
        Serial.println("Invalid or uninitialized robot number. Please set number (1-8).");
        lcd.clear();
        lcd.print("Set Robot Num: 1-8");
        while (!Serial.available()) {
            delay(100); // Wait for Serial input
        }
        number = Serial.parseInt();
        if (number >= 1 && number <= 8) {
            saveRobotNumber(number);
            lcd.clear();
            lcd.print("Robot Num Set: ");
            lcd.print(number);
            delay(2000);
        } else {
            Serial.println("Invalid input. Defaulting to robot number 1.");
            number = 1;
            saveRobotNumber(number);
        }
    }
    return number;
}

void saveQTableToEEPROM() {
    // Validate Q-table before saving
    validateQTable();
    
    int addr = QTABLE_ADDR;
    for (int state = 0; state < NUM_STATES; state++) {
        for (int action = 0; action < NUM_ACTIONS; action++) {
            // Convert float to bytes and store
            uint8_t* bytes = (uint8_t*)&qTable[state][action];
            for (int i = 0; i < sizeof(float); i++) {
                EEPROM.write(addr++, bytes[i]);
            }
        }
    }
    EEPROM.commit();
    Serial.println("Enhanced Q-table saved to EEPROM (25 states validated)");
}

void loadQTableFromEEPROM() {
    int addr = QTABLE_ADDR;
    for (int state = 0; state < NUM_STATES; state++) {
        for (int action = 0; action < NUM_ACTIONS; action++) {
            // Read bytes and convert back to float
            uint8_t bytes[sizeof(float)];
            for (int i = 0; i < sizeof(float); i++) {
                bytes[i] = EEPROM.read(addr++);
            }
            qTable[state][action] = *(float*)bytes;
        }
    }
    Serial.println("Enhanced Q-table loaded from EEPROM (25 states)");
    
    // Validate loaded data
    validateQTable();
}

// === NETWORK SETUP FUNCTIONS ===
void setup_ap() {
    WiFi.mode(WIFI_AP);
    WiFi.softAP(ssid, ap_password);
    Serial.println("AP Started");
    Serial.print("AP SSID: ");
    Serial.println(ssid);
    Serial.print("IP Address: ");
    Serial.println(WiFi.softAPIP());
}

void setup_ota() {
    ArduinoOTA.setHostname(ota_hostname);
    ArduinoOTA.onStart([]() {
        Serial.println("OTA Start");
        lcd.clear();
        lcd.print("OTA Update Start");
    });
    ArduinoOTA.onEnd([]() {
        Serial.println("\nOTA End");
        lcd.clear();
        lcd.print("OTA Update Done");
    });
    ArduinoOTA.onProgress([](unsigned int progress, unsigned int total) {
        Serial.printf("Progress: %u%%\r", (progress / (total / 100)));
        lcd.clear();
        lcd.print("OTA Progress: ");
        lcd.setCursor(0, 1);
        lcd.print((progress / (total / 100)));
        lcd.print("%");
    });
    ArduinoOTA.onError([](ota_error_t error) {
        Serial.printf("Error[%u]: ", error);
        lcd.clear();
        lcd.print("OTA Error");
        if (error == OTA_AUTH_ERROR) Serial.println("Auth Failed");
        else if (error == OTA_CONNECT_ERROR) Serial.println("Connect Failed");
        else if (error == OTA_RECEIVE_ERROR) Serial.println("Receive Failed");
        else if (error == OTA_END_ERROR) Serial.println("End Failed");
    });
    ArduinoOTA.begin();
    Serial.println("OTA Ready");
    Serial.print("OTA Hostname: ");
    Serial.println(ota_hostname);
}

// OTA task to run asynchronously
void otaTask(void *parameter) {
    for (;;) {
        ArduinoOTA.handle();
        vTaskDelay(10 / portTICK_PERIOD_MS);
    }
}

// === SENSOR FUNCTIONS ===
float getDistance() {
    float distance = sonar.ping_cm();
    if (distance == 0) {
        Serial.println("Warning: No echo received from SRF module.");
        return lastDistance;
    }
    Serial.print("Distance: ");
    Serial.print(distance);
    Serial.println(" cm");
    return distance;
}

// === ENHANCED SERVO CONTROL FUNCTIONS ===
void moveServoSmooth(Servo &servo, int from, int to, int stepDelay = 8) {
    if (from < to) {
        for (int a = from; a <= to; a += 1) {
            servo.write(a);
            delay(stepDelay);
        }
    } else {
        for (int a = from; a >= to; a -= 1) {
            servo.write(a);
            delay(stepDelay);
        }
    }
}

void moveToState(int state) {
    if (state < 0 || state >= NUM_STATES) return;
    
    // Get current positions
    int currentDownPos = servodown.read();
    int currentUpPos = servoup.read();
    
    // Get target positions
    int targetDownPos = servoDownPositions[state];
    int targetUpPos = servoUpPositions[state];
    
    // Calculate grid position for display
    int row = state / GRID_SIZE;
    int col = state % GRID_SIZE;
    
    // Move servos smoothly to new positions
    moveServoSmooth(servodown, currentDownPos, targetDownPos);
    moveServoSmooth(servoup, currentUpPos, targetUpPos);
    
    // Update LCD with enhanced state information
    lcd.clear();
    lcd.print("S");
    lcd.print(state);
    lcd.print(" R");
    lcd.print(row);
    lcd.print("C");
    lcd.print(col);
    lcd.setCursor(0, 1);
    lcd.print("D:");
    lcd.print(targetDownPos);
    lcd.print(" U:");
    lcd.print(targetUpPos);
    
    // Allow time for servos to reach position
    delay(MEASUREMENT_DELAY);
}

// === ENHANCED Q-LEARNING FUNCTIONS ===
void initializeQTable() {
    // Initialize all Q-values to zero
    for (int state = 0; state < NUM_STATES; state++) {
        for (int action = 0; action < NUM_ACTIONS; action++) {
            qTable[state][action] = 0.0;
        }
    }
    Serial.println("Enhanced Q-table initialized (25 states, 8 actions)");
    
    // Try to load existing Q-table from EEPROM
    loadQTableFromEEPROM();
    
    // Verify no NaN values after loading
    validateQTable();
}

int chooseAction(int state) {
    // Epsilon-greedy action selection
    if (random(100) < EXPLORATION_RATE * 100) {
        // Explore: choose random valid action
        return chooseRandomAction(state);
    } else {
        // Exploit: choose best known action
        return chooseBestAction(state);
    }
}

int chooseRandomAction(int state) {
    int validActions[NUM_ACTIONS];
    int numValidActions = getValidActions(state, validActions);
    
    if (numValidActions > 0) {
        return validActions[random(numValidActions)];
    }
    return 0; // Fallback
}

int chooseBestAction(int state) {
    float maxQ = -1000.0;
    int bestAction = 0;
    int validActions[NUM_ACTIONS];
    int numValidActions = getValidActions(state, validActions);
    
    // Find action with highest Q-value among valid actions
    for (int i = 0; i < numValidActions; i++) {
        int action = validActions[i];
        if (qTable[state][action] > maxQ) {
            maxQ = qTable[state][action];
            bestAction = action;
        }
    }
    
    return bestAction;
}

// Enhanced reward function with more sophisticated scoring
float executeAction(int nextState) {
    // Measure initial distance
    float initialDistance = getDistance();
    
    // Move to new state
    moveToState(nextState);
    
    // Measure final distance
    float finalDistance = getDistance();
    
    // Calculate movement and reward
    float movement = initialDistance - finalDistance;
    float reward = 0;
    
    // Enhanced reward function
    if (movement > MIN_MOVEMENT) {
        // Positive reward for forward movement (scaled by distance)
        reward = movement * 15 + 5; // Base reward + scaled movement
    } else if (movement < -MIN_MOVEMENT) {
        // Penalty for backward movement
        reward = movement * 8 - 2;
    } else {
        // Small penalty for no significant movement
        reward = -0.5;
    }
    
    // Bonus for getting very close to objects
    if (finalDistance < 10 && finalDistance > 3) {
        reward += 10; // Bonus for optimal distance
    } else if (finalDistance <= 3) {
        reward -= 5; // Penalty for getting too close
    }
    
    // Distance-based exploration bonus
    if (finalDistance < 50) {
        reward += (50 - finalDistance) * 0.2;
    }
    
    lastDistance = finalDistance;
    return reward;
}

void updateQTable(int state, int action, float reward, int nextState) {
    // Validate inputs
    if (state < 0 || state >= NUM_STATES || action < 0 || action >= NUM_ACTIONS) {
        Serial.println("Invalid state or action in updateQTable");
        return;
    }
    
    // Check for NaN in current Q-value
    if (isnan(qTable[state][action])) {
        Serial.println("Warning: NaN detected in Q-table, resetting to 0");
        qTable[state][action] = 0.0;
    }
    
    // Find maximum Q-value for next state
    float maxNextQ = getMaxQValue(nextState);
    
    // Validate maxNextQ
    if (isnan(maxNextQ)) {
        Serial.println("Warning: maxNextQ is NaN, setting to 0");
        maxNextQ = 0.0;
    }
    
    // Q-learning update equation
    float oldQ = qTable[state][action];
    float newQ = oldQ + LEARNING_RATE * (reward + DISCOUNT_FACTOR * maxNextQ - oldQ);
    
    // Check for NaN in result
    if (isnan(newQ)) {
        Serial.println("Warning: newQ is NaN, keeping old value");
        newQ = oldQ;
    }
    
    qTable[state][action] = newQ;

    Serial.print("S");
    Serial.print(state);
    Serial.print(" A");
    Serial.print(action);
    Serial.print(" OldQ:");
    Serial.print(oldQ, 2);
    Serial.print(" NewQ:");
    Serial.print(newQ, 2);
    Serial.print(" R:");
    Serial.print(reward, 2);
    Serial.print(" MaxQ:");
    Serial.println(maxNextQ, 2);
}

void validateQTable() {
    bool foundNaN = false;
    for (int state = 0; state < NUM_STATES; state++) {
        for (int action = 0; action < NUM_ACTIONS; action++) {
            if (isnan(qTable[state][action])) {
                qTable[state][action] = 0.0;
                foundNaN = true;
                Serial.print("Fixed NaN at Q[");
                Serial.print(state);
                Serial.print("][");
                Serial.print(action);
                Serial.println("]");
            }
        }
    }
    if (foundNaN) {
        Serial.println("Enhanced Q-table validation complete - NaN values fixed");
    }
}

float getMaxQValue(int state) {
    float maxQ = -999999.0;
    int validActions[NUM_ACTIONS];
    int numValidActions = getValidActions(state, validActions);
    
    if (numValidActions == 0) {
        return 0.0;
    }
    
    for (int i = 0; i < numValidActions; i++) {
        int action = validActions[i];
        if (qTable[state][action] > maxQ) {
            maxQ = qTable[state][action];
        }
    }
    
    return maxQ;
}

// === ENHANCED TRAINING FUNCTION ===
void doTraining() {
    currentMode = MODE_LEARNING;
    isLearning = true;
    
    lcd.clear();
    lcd.print("Enhanced Q-Learn");
    lcd.setCursor(0, 1);
    lcd.print("25 States Ready");
    delay(2000);
    
    Serial.println("=== Enhanced Q-Learning Training Started (5x5 Grid) ===");
    Serial.println("Episode, Step, State, Action, Reward, Distance, Row, Col");
    
    for (episode = 0; episode < MAX_EPISODES && isLearning; episode++) {
        totalReward = 0;
        currentState = 12; // Center of 5x5 grid
        moveToState(currentState);
        
        // Update LCD with episode info
        lcd.clear();
        lcd.print("Ep: ");
        lcd.print(episode + 1);
        lcd.print("/");
        lcd.print(MAX_EPISODES);
        lcd.setCursor(0, 1);
        lcd.print("Reward: ");

        for (currentStep = 0; currentStep < STEPS_PER_EPISODE; currentStep++) {
            // Choose action using epsilon-greedy policy
            int action = chooseAction(currentState);
            
            // Get next state from action
            int nextState = getNextStateFromAction(currentState, action);
            
            if (nextState == -1) {
                // Invalid action, try again
                continue;
            }
            
            // Execute action and measure reward
            float reward = executeAction(nextState);
            totalReward += reward;
            
            // Update Q-table
            updateQTable(currentState, action, reward, nextState);
            
            // Move to next state
            currentState = nextState;
            
            // Update LCD with current reward
            lcd.setCursor(8, 1);
            lcd.print("        ");
            lcd.setCursor(8, 1);
            lcd.print(totalReward, 1);
            
            // Enhanced step information
            int row = currentState / GRID_SIZE;
            int col = currentState % GRID_SIZE;
            Serial.print(episode + 1);
            Serial.print(", ");
            Serial.print(currentStep + 1);
            Serial.print(", ");
            Serial.print(currentState);
            Serial.print(", ");
            Serial.print(action);
            Serial.print(", ");
            Serial.print(reward, 2);
            Serial.print(", ");
            Serial.print(lastDistance, 1);
            Serial.print(", ");
            Serial.print(row);
            Serial.print(", ");
            Serial.println(col);
            
            // Check for Serial commands during training
            handleSerialCommands();
            
            delay(50); // Brief delay for stability
        }
        
        Serial.print("Episode ");
        Serial.print(episode + 1);
        Serial.print(" completed. Total reward: ");
        Serial.println(totalReward, 2);
    }
    
    // Save learned Q-table to EEPROM
    saveQTableToEEPROM();
    
    isLearning = false;
    hasLearnedBehavior = true;
    currentMode = MODE_IDLE;
    
    lcd.clear();
    lcd.print("Enhanced Training");
    lcd.setCursor(0, 1);
    lcd.print("Complete! 25 St.");
    delay(3000);
    
    Serial.println("=== Enhanced Q-Learning Training Completed ===");
}

// === ENHANCED DEMONSTRATION FUNCTION ===
void doLearnedBehavior() {
    if (!hasLearnedBehavior) {
        lcd.clear();
        lcd.print("No learned data");
        lcd.setCursor(0, 1);
        lcd.print("Train first!");
        delay(2000);
        return;
    }
    
    currentMode = MODE_DEMONSTRATION;
    
    lcd.clear();
    lcd.print("Enhanced Demo");
    lcd.setCursor(0, 1);
    lcd.print("5x5 Grid Policy");
    delay(2000);
    
    Serial.println("=== Enhanced Behavior Demonstration (5x5 Grid) ===");
    
    // Reset to center position
    currentState = 12; // Center of 5x5 grid
    moveToState(currentState);
    delay(1000);
    
    // Follow best learned policy
    for (int step = 0; step < 30; step++) {
        int bestAction = chooseBestAction(currentState);
        int nextState = getNextStateFromAction(currentState, bestAction);
        
        if (nextState != -1) {
            int row = currentState / GRID_SIZE;
            int col = currentState % GRID_SIZE;
            int nextRow = nextState / GRID_SIZE;
            int nextCol = nextState % GRID_SIZE;
            
            Serial.print("Step ");
            Serial.print(step + 1);
            Serial.print(": S");
            Serial.print(currentState);
            Serial.print("(");
            Serial.print(row);
            Serial.print(",");
            Serial.print(col);
            Serial.print(") -> A");
            Serial.print(bestAction);
            Serial.print(" -> S");
            Serial.print(nextState);
            Serial.print("(");
            Serial.print(nextRow);
            Serial.print(",");
            Serial.print(nextCol);
            Serial.print(") Q:");
            Serial.println(qTable[currentState][bestAction], 3);
            
            // Enhanced LCD display
            lcd.clear();
            lcd.print("Step:");
            lcd.print(step + 1);
            lcd.print(" Q:");
            lcd.print(qTable[currentState][bestAction], 1);
            lcd.setCursor(0, 1);
            lcd.print("(");
            lcd.print(row);
            lcd.print(",");
            lcd.print(col);
            lcd.print(")->(");
            lcd.print(nextRow);
            lcd.print(",");
            lcd.print(nextCol);
            lcd.print(")");
            
            moveToState(nextState);
            currentState = nextState;
            delay(2000);
        } else {
            break;
        }
    }
    
    currentMode = MODE_IDLE;
    lcd.clear();
    lcd.print("Enhanced Demo");
    lcd.setCursor(0, 1);
    lcd.print("Complete!");
    delay(2000);
}

// === ENHANCED HEALTH CHECK ===
void healthCheck() {
    currentMode = MODE_HEALTH_CHECK;
    
    lcd.clear();
    lcd.print("Enhanced Health");
    lcd.setCursor(0, 1);
    lcd.print("Check - 25 St.");
    delay(1500);

    // Test distance sensor
    float distance = getDistance();
    lcd.clear();
    if (distance < 0) {
        lcd.print("SRF Error!");
    } else {
        lcd.print("Dist: ");
        lcd.print(distance);
        lcd.print(" cm");
        lastDistance = distance;
    }
    delay(1500);

    // Test servo range across 5x5 grid
    lcd.clear();
    lcd.print("Testing 5x5 Grid");
    delay(1000);
    
    // Test corner positions
    int testStates[] = {0, 4, 12, 20, 24}; // Corners and center
    for (int i = 0; i < 5; i++) {
        moveToState(testStates[i]);
        delay(1000);
    }
    
    // Return to center
    moveToState(12);
    
    lcd.clear();
    lcd.print("Health Check OK");
    lcd.setCursor(0, 1);
    lcd.print("25 States Ready");
    delay(2000);
    
    currentMode = MODE_IDLE;
    systemReady = true;
}

// === ENHANCED SERIAL COMMANDS ===
void handleSerialCommands() {
    if (Serial.available()) {
        String command = Serial.readString();
        command.trim();
        command.toLowerCase();
        
        if (command == "train" || command == "t") {
            if (!isLearning) {
                Serial.println("Starting enhanced training (5x5 grid)...");
                doTraining();
            } else {
                Serial.println("Training already in progress!");
            }
        } else if (command == "demo" || command == "d") {
            if (!isLearning) {
                Serial.println("Starting enhanced demonstration...");
                doLearnedBehavior();
            } else {
                Serial.println("Cannot demo during training!");
            }
        } else if (command == "stop" || command == "s") {
            isLearning = false;
            currentMode = MODE_IDLE;
            Serial.println("Stopped current operation.");
        } else if (command == "health" || command == "h") {
            if (!isLearning) {
                healthCheck();
            } else {
                Serial.println("Cannot run health check during training!");
            }
        } else if (command == "reset" || command == "r") {
            if (!isLearning) {
                initializeQTable();
                hasLearnedBehavior = false;
                Serial.println("Enhanced Q-table reset (25 states).");
            } else {
                Serial.println("Cannot reset during training!");
            }
        } else if (command == "save") {
            saveQTableToEEPROM();
        } else if (command == "load") {
            loadQTableFromEEPROM();
            hasLearnedBehavior = true;
        } else if (command == "stats") {
            printQTableStats();
        } else if (command == "grid") {
            printGridVisualization();
        } else if (command == "help") {
            Serial.println("Enhanced Q-Learning Robot Commands:");
            Serial.println("train/t - Start enhanced training (5x5 grid)");
            Serial.println("demo/d - Demonstrate learned behavior");
            Serial.println("stop/s - Stop current operation");
            Serial.println("health/h - Run enhanced health check");
            Serial.println("reset/r - Reset Q-table (25 states)");
            Serial.println("save - Save Q-table to EEPROM");
            Serial.println("load - Load Q-table from EEPROM");
            Serial.println("stats - Show Q-table statistics");
            Serial.println("grid - Show grid visualization");
            Serial.println("help - Show this help message");
        }
    }
}

// === ENHANCED UTILITY FUNCTIONS ===
void printQTableStats() {
    float totalQ = 0;
    float maxQ = -999999;
    float minQ = 999999;
    int nonZeroCount = 0;
    
    Serial.println("=== Enhanced Q-Table Statistics (5x5 Grid) ===");
    
    for (int state = 0; state < NUM_STATES; state++) {
        for (int action = 0; action < NUM_ACTIONS; action++) {
            float q = qTable[state][action];
            totalQ += q;
            if (q != 0.0) nonZeroCount++;
            if (q > maxQ) maxQ = q;
            if (q < minQ) minQ = q;
        }
    }
    
    float avgQ = totalQ / (NUM_STATES * NUM_ACTIONS);
    float coverage = (float)nonZeroCount / (NUM_STATES * NUM_ACTIONS) * 100;
    
    Serial.print("Total Q-values: ");
    Serial.println(NUM_STATES * NUM_ACTIONS);
    Serial.print("Non-zero Q-values: ");
    Serial.println(nonZeroCount);
    Serial.print("Coverage: ");
    Serial.print(coverage, 1);
    Serial.println("%");
    Serial.print("Average Q-value: ");
    Serial.println(avgQ, 3);
    Serial.print("Max Q-value: ");
    Serial.println(maxQ, 3);
    Serial.print("Min Q-value: ");
    Serial.println(minQ, 3);
    
    // Show best learned actions for each state
    Serial.println("\nBest Actions per State:");
    for (int state = 0; state < NUM_STATES; state++) {
        int row = state / GRID_SIZE;
        int col = state % GRID_SIZE;
        int bestAction = chooseBestAction(state);
        float bestQ = qTable[state][bestAction];
        
        Serial.print("State ");
        Serial.print(state);
        Serial.print(" (");
        Serial.print(row);
        Serial.print(",");
        Serial.print(col);
        Serial.print("): Action ");
        Serial.print(bestAction);
        Serial.print(" (Q=");
        Serial.print(bestQ, 2);
        Serial.println(")");
    }
}

void printGridVisualization() {
    Serial.println("=== 5x5 Grid Visualization ===");
    Serial.println("Grid Layout with State Numbers:");
    
    for (int row = 0; row < GRID_SIZE; row++) {
        for (int col = 0; col < GRID_SIZE; col++) {
            int state = row * GRID_SIZE + col;
            Serial.print(state);
            if (state < 10) Serial.print(" ");
            Serial.print(" ");
        }
        Serial.println();
    }
    
    Serial.println("\nServo Positions by State:");
    Serial.println("State | Row,Col | Down | Up   | Status");
    Serial.println("------|---------|------|------|--------");
    
    for (int state = 0; state < NUM_STATES; state++) {
        int row = state / GRID_SIZE;
        int col = state % GRID_SIZE;
        int downPos = servoDownPositions[state];
        int upPos = servoUpPositions[state];
        
        Serial.print(state);
        if (state < 10) Serial.print(" ");
        Serial.print("    | ");
        Serial.print(row);
        Serial.print(",");
        Serial.print(col);
        Serial.print("     | ");
        Serial.print(downPos);
        if (downPos < 100) Serial.print(" ");
        if (downPos < 10) Serial.print(" ");
        Serial.print("  | ");
        Serial.print(upPos);
        if (upPos < 100) Serial.print(" ");
        if (upPos < 10) Serial.print(" ");
        Serial.print("  | ");
        
        if (state == 12) Serial.print("CENTER");
        else if (state == 0 || state == 4 || state == 20 || state == 24) Serial.print("CORNER");
        else if (row == 0 || row == 4 || col == 0 || col == 4) Serial.print("EDGE");
        else Serial.print("INNER");
        
        Serial.println();
    }
    
    Serial.println("\nAction Directions:");
    Serial.println("0=N, 1=NE, 2=E, 3=SE, 4=S, 5=SW, 6=W, 7=NW");
}