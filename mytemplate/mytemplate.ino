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
#define OBJECTIVE_ADDR 4  // EEPROM address for current objective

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

// === ROBOT OBJECTIVES ===
enum RobotObjective {
    OBJECTIVE_GET_CLOSE = 0,    // Approach objects/walls
    OBJECTIVE_GET_FAR = 1,      // Move away from objects/walls
    OBJECTIVE_MAINTAIN = 2,     // Maintain specific distance
    OBJECTIVE_EXPLORE = 3,      // Maximize distance variety
    OBJECTIVE_ADAPTIVE = 4      // Switch between behaviors
};

RobotObjective currentObjective = OBJECTIVE_GET_CLOSE;
String objectiveNames[] = {"GET_CLOSE", "GET_FAR", "MAINTAIN", "EXPLORE", "ADAPTIVE"};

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

// Adaptive objective variables
bool seekingClose = true;
int stepsInCurrentMode = 0;
float recentDistances[5] = {0, 0, 0, 0, 0};
int distanceIndex = 0;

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

// FreeRTOS task handle for OTA
TaskHandle_t otaTaskHandle = NULL;

// === OBJECTIVE MANAGEMENT FUNCTIONS ===
void saveObjectiveToEEPROM() {
    EEPROM.write(OBJECTIVE_ADDR, (uint8_t)currentObjective);
    EEPROM.commit();
    Serial.print("Saved objective: ");
    Serial.println(objectiveNames[currentObjective]);
}

void loadObjectiveFromEEPROM() {
    uint8_t obj = EEPROM.read(OBJECTIVE_ADDR);
    if (obj < 5) {
        currentObjective = (RobotObjective)obj;
        Serial.print("Loaded objective: ");
        Serial.println(objectiveNames[currentObjective]);
    } else {
        currentObjective = OBJECTIVE_GET_CLOSE;
        saveObjectiveToEEPROM();
    }
}

void setObjective(RobotObjective newObjective) {
    currentObjective = newObjective;
    saveObjectiveToEEPROM();
    
    // Reset learning state when changing objectives
    hasLearnedBehavior = false;
    
    lcd.clear();
    lcd.print("Objective Set:");
    lcd.setCursor(0, 1);
    lcd.print(objectiveNames[currentObjective]);
    delay(2000);
    
    Serial.print("Objective changed to: ");
    Serial.println(objectiveNames[currentObjective]);
    Serial.println("Previous learning reset. Train again for new behavior.");
}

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
    Serial.print("Q-table saved for objective: ");
    Serial.println(objectiveNames[currentObjective]);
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
    Serial.print("Q-table loaded for objective: ");
    Serial.println(objectiveNames[currentObjective]);
    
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

// === GRID NAVIGATION FUNCTIONS ===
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

// === MULTIPLE OBJECTIVE REWARD FUNCTIONS ===
float executeAction_GetClose(int nextState) {
    float initialDistance = getDistance();
    moveToState(nextState);
    float finalDistance = getDistance();
    
    float movement = initialDistance - finalDistance; // Positive = closer
    float reward = 0;
    
    // Reward getting closer
    if (movement > MIN_MOVEMENT) {
        reward = movement * 15 + 5; // High reward for approaching
    } else if (movement < -MIN_MOVEMENT) {
        reward = movement * 8 - 2; // Penalty for moving away
    } else {
        reward = -0.5; // Small penalty for no movement
    }
    
    // Optimal distance bonus (close but not too close)
    if (finalDistance < 10 && finalDistance > 3) {
        reward += 10; // Sweet spot bonus
    } else if (finalDistance <= 3) {
        reward -= 5; // Too close penalty
    }
    
    lastDistance = finalDistance;
    return reward;
}

float executeAction_GetFar(int nextState) {
    float initialDistance = getDistance();
    moveToState(nextState);
    float finalDistance = getDistance();
    
    float movement = finalDistance - initialDistance; // Positive = farther
    float reward = 0;
    
    // Reward getting farther
    if (movement > MIN_MOVEMENT) {
        reward = movement * 15 + 5; // High reward for moving away
    } else if (movement < -MIN_MOVEMENT) {
        reward = movement * 8 - 2; // Penalty for getting closer
    } else {
        reward = -0.5; // Small penalty for no movement
    }
    
    // Distance-based rewards
    if (finalDistance > 50) {
        reward += 10; // Bonus for being far away
    } else if (finalDistance < 10) {
        reward -= 5; // Penalty for being too close
    }
    
    // Progressive distance reward
    if (finalDistance > 100) {
        reward += 15; // Extra bonus for very far distances
    }
    
    lastDistance = finalDistance;
    return reward;
}

float executeAction_MaintainDistance(int nextState) {
    float initialDistance = getDistance();
    moveToState(nextState);
    float finalDistance = getDistance();
    
    float targetDistance = 20.0; // Target: 20cm from wall
    float tolerance = 3.0;        // ±3cm tolerance
    
    float reward = 0;
    
    // Calculate how close we are to target distance
    float distanceError = abs(finalDistance - targetDistance);
    
    if (distanceError <= tolerance) {
        // Perfect! We're within tolerance
        reward = 20 - distanceError * 2; // Higher reward for being closer to target
    } else {
        // Penalty increases with distance from target
        reward = -distanceError * 0.5;
    }
    
    // Bonus for improving (getting closer to target)
    float initialError = abs(initialDistance - targetDistance);
    if (distanceError < initialError) {
        reward += 5; // Improvement bonus
    }
    
    lastDistance = finalDistance;
    return reward;
}

float executeAction_Explore(int nextState) {
    float initialDistance = getDistance();
    moveToState(nextState);
    float finalDistance = getDistance();
    
    float reward = 0;
    
    // Store current distance in circular buffer
    recentDistances[distanceIndex] = finalDistance;
    distanceIndex = (distanceIndex + 1) % 5;
    
    // Calculate variance in recent distances (exploration reward)
    float mean = 0;
    for (int i = 0; i < 5; i++) {
        mean += recentDistances[i];
    }
    mean /= 5.0;
    
    float variance = 0;
    for (int i = 0; i < 5; i++) {
        variance += pow(recentDistances[i] - mean, 2);
    }
    variance /= 5.0;
    
    // Higher variance = better exploration
    reward = variance * 0.1;
    
    // Prevent getting too close or too far
    if (finalDistance < 5) {
        reward -= 10; // Safety penalty
    } else if (finalDistance > 150) {
        reward -= 5; // Don't go too far
    }
    
    // Bonus for new distances
    bool isNewDistance = true;
    for (int i = 0; i < 4; i++) {
        if (abs(recentDistances[i] - finalDistance) < 5) {
            isNewDistance = false;
            break;
        }
    }
    if (isNewDistance) {
        reward += 5; // Exploration bonus
    }
    
    lastDistance = finalDistance;
    return reward;
}

float executeAction_Adaptive(int nextState) {
    float initialDistance = getDistance();
    moveToState(nextState);
    float finalDistance = getDistance();
    
    stepsInCurrentMode++;
    float reward = 0;
    
    if (seekingClose) {
        // Currently trying to get close
        float movement = initialDistance - finalDistance;
        if (movement > MIN_MOVEMENT) {
            reward = movement * 12 + 3;
        } else if (movement < -MIN_MOVEMENT) {
            reward = movement * 6;
        }
        
        // Switch to "get far" mode if we're close enough
        if (finalDistance < 15 || stepsInCurrentMode > 25) {
            seekingClose = false;
            stepsInCurrentMode = 0;
            lcd.clear();
            lcd.print("Mode: GET FAR");
            delay(1000);
            Serial.println("Adaptive: Switching to GET FAR mode");
        }
    } else {
        // Currently trying to get far
        float movement = finalDistance - initialDistance;
        if (movement > MIN_MOVEMENT) {
            reward = movement * 12 + 3;
        } else if (movement < -MIN_MOVEMENT) {
            reward = movement * 6;
        }
        
        // Switch to "get close" mode if we're far enough
        if (finalDistance > 50 || stepsInCurrentMode > 25) {
            seekingClose = true;
            stepsInCurrentMode = 0;
            lcd.clear();
            lcd.print("Mode: GET CLOSE");
            delay(1000);
            Serial.println("Adaptive: Switching to GET CLOSE mode");
        }
    }
    
    lastDistance = finalDistance;
    return reward;
}

// Main execute action function that calls appropriate objective function
float executeAction(int nextState) {
    switch (currentObjective) {
        case OBJECTIVE_GET_CLOSE:
            return executeAction_GetClose(nextState);
        case OBJECTIVE_GET_FAR:
            return executeAction_GetFar(nextState);
        case OBJECTIVE_MAINTAIN:
            return executeAction_MaintainDistance(nextState);
        case OBJECTIVE_EXPLORE:
            return executeAction_Explore(nextState);
        case OBJECTIVE_ADAPTIVE:
            return executeAction_Adaptive(nextState);
        default:
            return executeAction_GetClose(nextState);
    }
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
    lcd.print("Training for:");
    lcd.setCursor(0, 1);
    lcd.print(objectiveNames[currentObjective]);
    delay(3000);
    
    Serial.println("=== Enhanced Q-Learning Training Started ===");
    Serial.print("Objective: ");
    Serial.println(objectiveNames[currentObjective]);
    Serial.println("Episode, Step, State, Action, Reward, Distance, Row, Col");
    
    for (episode = 0; episode < MAX_EPISODES && isLearning; episode++) {
        totalReward = 0;
        currentState = 12; // Center of 5x5 grid
        moveToState(currentState);
        
        // Reset adaptive variables for each episode
        if (currentObjective == OBJECTIVE_ADAPTIVE) {
            seekingClose = true;
            stepsInCurrentMode = 0;
        }
        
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
            
            // Execute action and measure reward based on current objective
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
        Serial.print(totalReward, 2);
        Serial.print(" (");
        Serial.print(objectiveNames[currentObjective]);
        Serial.println(")");
    }
    
    // Save learned Q-table to EEPROM
    saveQTableToEEPROM();
    
    isLearning = false;
    hasLearnedBehavior = true;
    currentMode = MODE_IDLE;
    
    lcd.clear();
    lcd.print("Training Done!");
    lcd.setCursor(0, 1);
    lcd.print(objectiveNames[currentObjective]);
    delay(3000);
    
    Serial.println("=== Enhanced Q-Learning Training Completed ===");
    Serial.print("Trained for objective: ");
    Serial.println(objectiveNames[currentObjective]);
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
    lcd.print("Demo:");
    lcd.setCursor(0, 1);
    lcd.print(objectiveNames[currentObjective]);
    delay(2000);
    
    Serial.println("=== Enhanced Behavior Demonstration ===");
    Serial.print("Demonstrating objective: ");
    Serial.println(objectiveNames[currentObjective]);
    
    // Reset to center position
    currentState = 12; // Center of 5x5 grid
    moveToState(currentState);
    delay(1000);
    
    // Reset adaptive variables for demonstration
    if (currentObjective == OBJECTIVE_ADAPTIVE) {
        seekingClose = true;
        stepsInCurrentMode = 0;
    }
    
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
            
            // Execute the action to show the learned behavior
            executeAction(nextState);
            currentState = nextState;
            delay(1500);
        } else {
            break;
        }
    }
    
    currentMode = MODE_IDLE;
    lcd.clear();
    lcd.print("Demo Complete!");
    lcd.setCursor(0, 1);
    lcd.print(objectiveNames[currentObjective]);
    delay(2000);
}

// === ENHANCED HEALTH CHECK ===
void healthCheck() {
    currentMode = MODE_HEALTH_CHECK;
    
    lcd.clear();
    lcd.print("Health Check");
    lcd.setCursor(0, 1);
    lcd.print("Multi-Objective");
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
    
    // Test corner positions and center
    int testStates[] = {0, 4, 12, 20, 24}; // Corners and center
    for (int i = 0; i < 5; i++) {
        moveToState(testStates[i]);
        delay(1000);
    }
    
    // Return to center
    moveToState(12);
    
    // Display current objective
    lcd.clear();
    lcd.print("Health OK");
    lcd.setCursor(0, 1);
    lcd.print("Obj: ");
    lcd.print(objectiveNames[currentObjective]);
    delay(2000);
    
    currentMode = MODE_IDLE;
    systemReady = true;
}

// === ENHANCED UTILITY FUNCTIONS ===
void printQTableStats() {
    float totalQ = 0;
    float maxQ = -999999;
    float minQ = 999999;
    int nonZeroCount = 0;
    
    Serial.println("=== Enhanced Q-Table Statistics ===");
    Serial.print("Current Objective: ");
    Serial.println(objectiveNames[currentObjective]);
    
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
    Serial.print("Current Objective: ");
    Serial.println(objectiveNames[currentObjective]);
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
    
    Serial.println("\nObjective Descriptions:");
    Serial.println("GET_CLOSE: Approach objects/walls safely");
    Serial.println("GET_FAR: Move away from objects/walls");
    Serial.println("MAINTAIN: Keep exactly 20cm from objects");
    Serial.println("EXPLORE: Maximize distance variety");
    Serial.println("ADAPTIVE: Switch between close/far modes");
}

// === ENHANCED SERIAL COMMANDS ===
void handleSerialCommands() {
    if (Serial.available()) {
        String command = Serial.readString();
        command.trim();
        command.toLowerCase();
        
        if (command == "train" || command == "t") {
            if (!isLearning) {
                Serial.print("Starting training for objective: ");
                Serial.println(objectiveNames[currentObjective]);
                doTraining();
            } else {
                Serial.println("Training already in progress!");
            }
        } else if (command == "demo" || command == "d") {
            if (!isLearning) {
                Serial.print("Starting demonstration for: ");
                Serial.println(objectiveNames[currentObjective]);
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
                Serial.println("Q-table reset for current objective.");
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
        } else if (command == "close") {
            setObjective(OBJECTIVE_GET_CLOSE);
        } else if (command == "far") {
            setObjective(OBJECTIVE_GET_FAR);
        } else if (command == "maintain") {
            setObjective(OBJECTIVE_MAINTAIN);
        } else if (command == "explore") {
            setObjective(OBJECTIVE_EXPLORE);
        } else if (command == "adaptive") {
            setObjective(OBJECTIVE_ADAPTIVE);
        } else if (command == "objective" || command == "obj") {
            Serial.print("Current objective: ");
            Serial.println(objectiveNames[currentObjective]);
            Serial.println("Available objectives:");
            Serial.println("close - Approach objects/walls");
            Serial.println("far - Move away from objects/walls");  
            Serial.println("maintain - Keep 20cm distance");
            Serial.println("explore - Maximize distance variety");
            Serial.println("adaptive - Switch between behaviors");
        } else if (command == "help") {
            Serial.println("=== Multi-Objective Q-Learning Robot Commands ===");
            Serial.println("TRAINING:");
            Serial.println("train/t - Start training for current objective");
            Serial.println("demo/d - Demonstrate learned behavior");
            Serial.println("stop/s - Stop current operation");
            Serial.println("reset/r - Reset Q-table");
            Serial.println("");
            Serial.println("OBJECTIVES:");
            Serial.println("close - Set objective: GET CLOSE to objects");
            Serial.println("far - Set objective: GET FAR from objects");
            Serial.println("maintain - Set objective: MAINTAIN 20cm distance");
            Serial.println("explore - Set objective: EXPLORE environment");
            Serial.println("adaptive - Set objective: ADAPTIVE switching");
            Serial.println("objective/obj - Show current objective");
            Serial.println("");
            Serial.println("UTILITIES:");
            Serial.println("health/h - Run system health check");
            Serial.println("save - Save Q-table to EEPROM");
            Serial.println("load - Load Q-table from EEPROM");
            Serial.println("stats - Show Q-table statistics");
            Serial.println("grid - Show 5x5 grid layout");
            Serial.println("help - Show this help message");
            Serial.println("");
            Serial.print("Current objective: ");
            Serial.println(objectiveNames[currentObjective]);
        }
    }
}

// === SETUP FUNCTION ===
void setup() {
    Serial.begin(9600);
    delay(1000);

    // Initialize EEPROM with larger size for enhanced Q-table
    EEPROM.begin(EEPROM_SIZE);

    // Read or set robot number
    robot_number = readRobotNumber();
    snprintf(ssid, sizeof(ssid), "%s%d", base_ssid, robot_number);
    snprintf(ota_hostname, sizeof(ota_hostname), "%s%d", base_ota_hostname, robot_number);

    // Load saved objective
    loadObjectiveFromEEPROM();

    // Initialize AP and OTA
    setup_ap();
    setup_ota();

    // Start OTA task
    xTaskCreatePinnedToCore(
        otaTask,        
        "OTATask",      
        4096,           
        NULL,           
        1,              
        &otaTaskHandle, 
        1               
    );

    // Initialize LCD
    lcd.init();
    lcd.backlight();
    lcd.clear();
    lcd.print("Multi-Obj Robot");
    lcd.setCursor(0, 1);
    lcd.print("Bot ");
    lcd.print(robot_number);
    lcd.print(" - 5x5");
    delay(2000);

    // Show current objective
    lcd.clear();
    lcd.print("Objective:");
    lcd.setCursor(0, 1);
    lcd.print(objectiveNames[currentObjective]);
    delay(3000);

    // Attach servos with enhanced pulse widths for better precision
    servodown.attach(control_servo_down, 500, 2500);
    servoup.attach(control_servo_up, 500, 2500);

    // Set servos to center position (state 12)
    servodown.write(servoDownPositions[12]);
    servoup.write(servoUpPositions[12]);
    delay(1000);

    // Initialize enhanced Q-learning system
    initializeQTable();
    randomSeed(analogRead(A0));

    // Notify enhanced setup completion
    lcd.clear();
    lcd.print("Multi-Obj Setup");
    lcd.setCursor(0, 1);
    lcd.print("Complete!");
    delay(2000);
    
    // Run enhanced health check
    healthCheck();
    
    // Display ready message
    lcd.clear();
    lcd.print("Multi-Obj Ready!");
    lcd.setCursor(0, 1);
    lcd.print("Send 'help'");
    
    Serial.println("=== Multi-Objective ESP32 Q-Learning Robot Ready ===");
    Serial.println("Features: 5x5 Grid (25 states), 8-directional movement");
    Serial.println("Objectives: GET_CLOSE, GET_FAR, MAINTAIN, EXPLORE, ADAPTIVE");
    Serial.print("Current objective: ");
    Serial.println(objectiveNames[currentObjective]);
    Serial.println("Send 'help' for all available commands");
    Serial.println("Send 'objective' to see available objectives");
}

// === ENHANCED MAIN LOOP ===
void loop() {
    // Handle Serial commands
    handleSerialCommands();
    
    // Enhanced robot behavior loop
    if (currentMode == MODE_IDLE && systemReady) {
        static unsigned long lastUpdate = 0;
        static bool autoStartComplete = false;
        static unsigned long lastDemoTime = 0;
        
        // Auto-start training if not done yet for current objective
        if (!hasLearnedBehavior && !autoStartComplete) {
            lcd.clear();
            lcd.print("Auto Training:");
            lcd.setCursor(0, 1);
            lcd.print(objectiveNames[currentObjective]);
            delay(5000);
            
            Serial.print("Auto-starting training for objective: ");
            Serial.println(objectiveNames[currentObjective]);
            doTraining();
            autoStartComplete = true;
        }
        
        // Continuous demonstration of learned behavior
        if (hasLearnedBehavior && !isLearning) {
            // Run demonstration every 20 seconds (longer for complex behaviors)
            if (millis() - lastDemoTime > 20000) {
                Serial.print("Running learned behavior for: ");
                Serial.println(objectiveNames[currentObjective]);
                doLearnedBehavior();
                lastDemoTime = millis();
                
                // Enhanced waiting display
                lcd.clear();
                lcd.print("Demo Done!");
                delay(2000);
                
                lcd.clear();
                lcd.print("Next Demo:");
                lcd.setCursor(0, 1);
                lcd.print("20 seconds");
                delay(3000);
            }
        }
        
        // Enhanced status updates every 3 seconds
        if (millis() - lastUpdate > 3000) {
            if (!isLearning && hasLearnedBehavior) {
                unsigned long timeToNext = 20000 - (millis() - lastDemoTime);
                
                lcd.clear();
                lcd.print(objectiveNames[currentObjective]);
                lcd.setCursor(0, 1);
                lcd.print("Next: ");
                lcd.print(timeToNext / 1000);
                lcd.print("s");
            } else if (!hasLearnedBehavior) {
                lcd.clear();
                lcd.print("Multi-Obj Robot");
                lcd.setCursor(0, 1);
                lcd.print("Preparing...");
            }
            lastUpdate = millis();
        }
    }
    
    delay(50); // Optimized delay for enhanced performance
}