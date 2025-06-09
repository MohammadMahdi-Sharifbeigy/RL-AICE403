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
#define EEPROM_SIZE 512  // Increased size for Q-table storage
#define ROBOT_NUM_ADDR 0 // EEPROM address for robot number
#define QTABLE_ADDR 4    // Starting address for Q-table in EEPROM

// === Q-LEARNING PARAMETERS ===
#define NUM_STATES 9          // 3x3 grid of arm positions (0-8)
#define NUM_ACTIONS 8         // 8 possible actions (transitions between states)
#define LEARNING_RATE 0.8     // Alpha: how fast the robot learns (0.0 - 1.0)
#define DISCOUNT_FACTOR 0.95  // Gamma: importance of future rewards (0.0 - 1.0)
#define EXPLORATION_RATE 0.3  // Epsilon: probability of random action (0.0 - 1.0)
#define MAX_EPISODES 50       // Number of learning episodes
#define STEPS_PER_EPISODE 30  // Maximum steps per episode
#define MIN_MOVEMENT 1.5      // Minimum distance change to consider movement (cm)
#define MEASUREMENT_DELAY 800 // Delay between distance measurements (ms)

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

// === Q-LEARNING VARIABLES ===
float qTable[NUM_STATES][NUM_ACTIONS];  // Q-learning table
int currentState = 4;                   // Start at center position (state 4)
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

// State to servo position mapping (3x3 grid)
// State layout:
// 0 1 2
// 3 4 5  
// 6 7 8
int servoDownPositions[NUM_STATES] = {0, 45, 90, 0, 45, 90, 0, 45, 90};
int servoUpPositions[NUM_STATES] = {135, 135, 135, 90, 90, 90, 45, 45, 45};

// Action to state transition mapping
int actionToState[NUM_STATES][NUM_ACTIONS] = {
  // From state 0: can go to 1, 3, 4
  {1, 3, 4, -1, -1, -1, -1, -1},
  // From state 1: can go to 0, 2, 3, 4, 5
  {0, 2, 3, 4, 5, -1, -1, -1},
  // From state 2: can go to 1, 4, 5
  {1, 4, 5, -1, -1, -1, -1, -1},
  // From state 3: can go to 0, 1, 4, 6, 7
  {0, 1, 4, 6, 7, -1, -1, -1},
  // From state 4: can go to all adjacent states
  {0, 1, 2, 3, 5, 6, 7, 8},
  // From state 5: can go to 1, 2, 4, 7, 8
  {1, 2, 4, 7, 8, -1, -1, -1},
  // From state 6: can go to 3, 4, 7
  {3, 4, 7, -1, -1, -1, -1, -1},
  // From state 7: can go to 3, 4, 5, 6, 8
  {3, 4, 5, 6, 8, -1, -1, -1},
  // From state 8: can go to 4, 5, 7
  {4, 5, 7, -1, -1, -1, -1, -1}
};

// FreeRTOS task handle for OTA
TaskHandle_t otaTaskHandle = NULL;

// === EEPROM FUNCTIONS ===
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
    Serial.println("Q-table saved to EEPROM (validated)");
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
    Serial.println("Q-table loaded from EEPROM");
    
    // Validate loaded data
    validateQTable();
}

// === NETWORK SETUP FUNCTIONS ===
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

// === SENSOR FUNCTIONS ===
float getDistance()
{
    float distance = sonar.ping_cm(); // Get distance in cm
    if (distance == 0)
    {
        Serial.println("Warning: No echo received from SRF module.");
        return lastDistance; // Return last known distance if sensor fails
    }
    Serial.print("Distance: ");
    Serial.print(distance);
    Serial.println(" cm");
    return distance;
}

// === SERVO CONTROL FUNCTIONS ===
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

void moveToState(int state) {
    if (state < 0 || state >= NUM_STATES) return;
    
    // Get target positions
    int downPos = servoDownPositions[state];
    int upPos = servoUpPositions[state];
    
    // Move servos to positions corresponding to the state
    servodown.write(downPos);
    servoup.write(upPos);
    
    // Update LCD with current state
    lcd.clear();
    lcd.print("State: ");
    lcd.print(state);
    lcd.setCursor(0, 1);
    lcd.print("Down:");
    lcd.print(downPos);
    lcd.print(" Up:");
    lcd.print(upPos);
    delay(2000);
    
    // Allow time for servos to reach position
    delay(MEASUREMENT_DELAY);
}

// === Q-LEARNING FUNCTIONS ===
void initializeQTable() {
    // Initialize all Q-values to small positive values
    for (int state = 0; state < NUM_STATES; state++) {
        for (int action = 0; action < NUM_ACTIONS; action++) {
            qTable[state][action] = 0.0;  // Changed from 0.01 to 0.0
        }
    }
    Serial.println("Q-table initialized with zeros.");
    
    // Try to load existing Q-table from EEPROM
    loadQTableFromEEPROM();
    
    // Verify no NaN values after loading
    for (int state = 0; state < NUM_STATES; state++) {
        for (int action = 0; action < NUM_ACTIONS; action++) {
            if (isnan(qTable[state][action])) {
                qTable[state][action] = 0.0;
                Serial.print("Fixed NaN at state ");
                Serial.print(state);
                Serial.print(", action ");
                Serial.println(action);
            }
        }
    }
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
    int numValidActions = 0;
    
    // Find all valid actions from current state
    for (int action = 0; action < NUM_ACTIONS; action++) {
        if (actionToState[state][action] != -1) {
            validActions[numValidActions++] = action;
        }
    }
    
    // Return random valid action
    if (numValidActions > 0) {
        return validActions[random(numValidActions)];
    }
    return 0; // Fallback
}

int chooseBestAction(int state) {
    float maxQ = -1000.0;
    int bestAction = 0;
    
    // Find action with highest Q-value
    for (int action = 0; action < NUM_ACTIONS; action++) {
        if (actionToState[state][action] != -1 && qTable[state][action] > maxQ) {
            maxQ = qTable[state][action];
            bestAction = action;
        }
    }
    
    return bestAction;
}

int getNextState(int currentState, int action) {
    if (action < NUM_ACTIONS) {
        return actionToState[currentState][action];
    }
    return -1;
}

float executeAction(int nextState) {
    // Measure initial distance
    float initialDistance = getDistance();
    
    // Move to new state
    moveToState(nextState);
    
    // Measure final distance
    float finalDistance = getDistance();
    
    // Calculate reward based on movement
    float movement = initialDistance - finalDistance; // Positive = forward movement
    
    // Reward function: positive for forward movement, negative for backward
    float reward = 0;
    if (movement > MIN_MOVEMENT) {
        reward = movement * 10; // Scale up positive movement
    } else if (movement < -MIN_MOVEMENT) {
        reward = movement * 5;  // Penalize backward movement
    } else {
        reward = -1; // Small penalty for no movement
    }
    
    lastDistance = finalDistance;
    return reward;
}

void updateQTable(int state, int action, float reward, int nextState) {
    // Validate inputs first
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
    
    // Q-learning update equation:
    // Q(s,a) = Q(s,a) + α[r + γ·max(Q(s',a')) - Q(s,a)]
    float oldQ = qTable[state][action];
    float newQ = oldQ + LEARNING_RATE * (reward + DISCOUNT_FACTOR * maxNextQ - oldQ);
    
    // Check for NaN in result
    if (isnan(newQ)) {
        Serial.println("Warning: newQ is NaN, keeping old value");
        newQ = oldQ;
    }
    
    qTable[state][action] = newQ;

    Serial.print("State: ");
    Serial.print(state);
    Serial.print(", Action: ");
    Serial.print(action);
    Serial.print(", OldQ: ");
    Serial.print(oldQ);
    Serial.print(", NewQ: ");
    Serial.print(newQ);
    Serial.print(", Reward: ");
    Serial.print(reward);
    Serial.print(", MaxNextQ: ");
    Serial.println(maxNextQ);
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
        Serial.println("Q-table validation complete - NaN values fixed");
    }
}

float getMaxQValue(int state) {
    float maxQ = -999999.0;  // Start with very low value
    bool foundValidAction = false;
    
    for (int action = 0; action < NUM_ACTIONS; action++) {
        if (actionToState[state][action] != -1) {  // Valid action
            foundValidAction = true;
            if (qTable[state][action] > maxQ) {
                maxQ = qTable[state][action];
            }
        }
    }
    
    // If no valid actions found, return 0 instead of negative value
    if (!foundValidAction) {
        return 0.0;
    }
    
    return maxQ;
}

// === MAIN Q-LEARNING TRAINING FUNCTION ===
void doTraining()
{
    currentMode = MODE_LEARNING;
    isLearning = true;
    
    lcd.clear();
    lcd.print("Starting Q-Learning");
    delay(1000);
    lcd.setCursor(0, 1);
    lcd.print("Episode: 0");
    delay(1000);
    
    Serial.println("=== Q-Learning Training Started ===");
    Serial.println("Episode, Step, State, Action, Reward, Distance");
    
    for (episode = 0; episode < MAX_EPISODES && isLearning; episode++) {
        totalReward = 0;
        currentState = 4; // Reset to center position
        moveToState(currentState);
        
        // Update LCD with episode info
        lcd.clear();
        lcd.print("Episode: ");
        delay(2000);
        lcd.print(episode + 1);
        lcd.setCursor(0, 1);
        lcd.print("Reward:");
        delay(2000);

        for (currentStep = 0; currentStep < STEPS_PER_EPISODE; currentStep++) {
            // Choose action using epsilon-greedy policy
            int action = chooseAction(currentState);
            
            // Get next state from action
            int nextState = getNextState(currentState, action);
            
            if (nextState == -1) {
                // Invalid action, try again
                continue;
            }
            
            // Execute action and measure reward
            float reward = executeAction(nextState);
            totalReward += reward;
            
            // Update Q-table using Q-learning equation
            updateQTable(currentState, action, reward, nextState);
            
            // Move to next state
            currentState = nextState;
            
            // Update LCD with current reward
            lcd.setCursor(8, 1);
            lcd.print("        "); // Clear old reward
            lcd.setCursor(8, 1);
            lcd.print(totalReward, 1);
            delay(2000);
            
            // Print step information
            Serial.print(episode + 1);
            Serial.print(", ");
            Serial.print(currentStep + 1);
            Serial.print(", ");
            Serial.print(currentState);
            Serial.print(", ");
            Serial.print(action);
            Serial.print(", ");
            Serial.print(reward);
            Serial.print(", ");
            Serial.println(lastDistance);
            
            // Check for Serial commands during training
            handleSerialCommands();
            
            delay(100); // Brief delay for LCD updates
        }
        
        Serial.print("Episode ");
        Serial.print(episode + 1);
        Serial.print(" completed. Total reward: ");
        Serial.println(totalReward);
    }
    
    // Save learned Q-table to EEPROM
    saveQTableToEEPROM();
    
    isLearning = false;
    hasLearnedBehavior = true;
    currentMode = MODE_IDLE;
    
    lcd.clear();
    lcd.print("Training Complete!");
    delay(5000);
    lcd.clear();
    lcd.setCursor(0, 1);
    lcd.print("Q-table saved");
    delay(3000);
    
    Serial.println("=== Q-Learning Training Completed ===");
}

// === LEARNED BEHAVIOR DEMONSTRATION ===
void doLearnedBehavior()
{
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
    lcd.print("Demonstrating");
    delay(2000);
    lcd.clear();
    lcd.setCursor(0, 1);
    lcd.print("Learned Behavior");
    delay(2000);
    
    Serial.println("=== Demonstrating Learned Behavior ===");
    
    // Reset to starting position
    currentState = 4;
    moveToState(currentState);
    delay(1000);
    
    // Follow best learned policy for several steps
    for (int step = 0; step < 20; step++) {
        int bestAction = chooseBestAction(currentState);
        int nextState = getNextState(currentState, bestAction);
        
        if (nextState != -1) {
            Serial.print("State: ");
            Serial.print(currentState);
            Serial.print(" -> Action: ");
            Serial.print(bestAction);
            Serial.print(" -> Next State: ");
            Serial.print(nextState);
            Serial.print(" (Q-value: ");
            Serial.print(qTable[currentState][bestAction]);
            Serial.println(")");
            
            // Update LCD
            lcd.clear();
            lcd.print("Step: ");
            lcd.print(step + 1);
            lcd.setCursor(0, 1);
            lcd.print("S");
            lcd.print(currentState);
            lcd.print("->S");
            lcd.print(nextState);
            lcd.print(" Q:");
            lcd.print(qTable[currentState][bestAction], 1);
            delay(4000);
            
            moveToState(nextState);
            currentState = nextState;
            delay(1500);
        } else {
            break;
        }
    }
    
    currentMode = MODE_IDLE;
    lcd.clear();
    lcd.print("Demo Complete");
    delay(2000);
}

// === HEALTH CHECK FUNCTION ===
void healthCheck()
{
    currentMode = MODE_HEALTH_CHECK;
    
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
        lastDistance = distance;
    }
    delay(1000);

    // 3. Test servo movements
    lcd.clear();
    lcd.print("Testing Servos");
    
    servodown.write(90);
    servoup.write(90);
    delay(1000);
    
    // 4. Move servos back to initial position
    servodown.write(0);
    servoup.write(180);
    lcd.clear();
    lcd.print("Servos Reset");
    delay(1000);

    // 5. Print completion message
    lcd.clear();
    lcd.print("Health Check Done");
    delay(1500);
    
    currentMode = MODE_IDLE;
    systemReady = true;
    lcd.clear();
}

// === Serial COMMAND HANDLING ===
void handleSerialCommands() {
    if (Serial.available()) {
        String command = Serial.readString();
        command.trim();
        command.toLowerCase();
        
        if (command == "train" || command == "t") {
            if (!isLearning) {
                Serial.println("Starting training...");
                doTraining();
            } else {
                Serial.println("Training already in progress!");
            }
        } else if (command == "demo" || command == "d") {
            if (!isLearning) {
                Serial.println("Starting demonstration...");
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
                Serial.println("Q-table reset.");
            } else {
                Serial.println("Cannot reset during training!");
            }
        } else if (command == "save") {
            saveQTableToEEPROM();
        } else if (command == "load") {
            loadQTableFromEEPROM();
            hasLearnedBehavior = true;
        } else if (command == "help") {
            Serial.println("Available commands:");
            Serial.println("train/t - Start Q-learning training");
            Serial.println("demo/d - Demonstrate learned behavior");
            Serial.println("stop/s - Stop current operation");
            Serial.println("health/h - Run health check");
            Serial.println("reset/r - Reset Q-table");
            Serial.println("save - Save Q-table to EEPROM");
            Serial.println("load - Load Q-table from EEPROM");
            Serial.println("help - Show this help message");
        }
    }
}

// === SETUP FUNCTION ===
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
    lcd.print("RL Robot ");
    lcd.print(robot_number);
    lcd.setCursor(0, 1);
    lcd.print("Setup");
    delay(1000);

    // Attach servos with min/max pulse widths
    servodown.attach(control_servo_down, 600, 2400);
    servoup.attach(control_servo_up, 600, 2400);

    // Set servos to initial position
    servodown.write(0);
    servoup.write(180);

    // Initialize Q-learning system
    initializeQTable();
    randomSeed(analogRead(A0)); // Seed random number generator

    // Notify setup completion
    lcd.clear();
    lcd.print("Setup Completed");
    delay(2000);
    
    // Run initial health check
    healthCheck();
    
    // Display ready message and commands
    lcd.clear();
    lcd.print("Robot Ready!");
    lcd.setCursor(0, 1);
    lcd.print("Send 'help' cmd");
    
    Serial.println("=== ESP32 Q-Learning Robot Ready ===");
    Serial.println("Send 'help' for available commands");
    Serial.println("Commands: train, demo, health, stop, reset, save, load, help");
}

// === MAIN LOOP ===
void loop()
{
    // Handle Serial commands
    handleSerialCommands();
    
    // Main robot behavior loop
    if (currentMode == MODE_IDLE && systemReady) {
        static unsigned long lastUpdate = 0;
        static bool autoStartComplete = false;
        
        // Auto-start training if not done yet
        if (!hasLearnedBehavior && !autoStartComplete) {
            lcd.clear();
            lcd.print("Auto-starting");
            lcd.setCursor(0, 1);
            lcd.print("Training in 3s...");
            delay(3000);
            
            Serial.println("Auto-starting Q-Learning training...");
            doTraining();
            autoStartComplete = true;
        }
        
        // If training is complete, continuously demonstrate learned behavior
        if (hasLearnedBehavior && !isLearning) {
            static unsigned long lastDemoTime = 0;
            
            // Run demonstration every 10 seconds
            if (millis() - lastDemoTime > 10000) {
                Serial.println("Running learned behavior demonstration...");
                doLearnedBehavior();
                lastDemoTime = millis();
                
                // Wait 5 seconds before next demonstration
                lcd.clear();
                lcd.print("Demo Complete");
                delay(1000);
                lcd.setCursor(0, 1);
                lcd.print("Next in 10s...");
                delay(5000);
            }
        }
        
        // Update LCD status every 5 seconds (when not running demos)
        if (millis() - lastUpdate > 5000) {
            if (!isLearning && hasLearnedBehavior) {
                static unsigned long nextDemo = 0;
                nextDemo = 10000 - (millis() - lastActionTime);
                
                lcd.clear();
                lcd.print("Robot ");
                lcd.print(robot_number);
                lcd.print(" Active");
                lcd.setCursor(0, 1);
                lcd.print("Next demo: ");
                lcd.print(nextDemo / 1000);
                lcd.print("s");
            } else if (!hasLearnedBehavior) {
                lcd.clear();
                lcd.print("Robot ");
                lcd.print(robot_number);
                lcd.print(" Ready");
                lcd.setCursor(0, 1);
                lcd.print("Preparing...");
            }
            lastUpdate = millis();
        }
    }
    
    delay(100); // Small delay to prevent excessive loop iterations
}