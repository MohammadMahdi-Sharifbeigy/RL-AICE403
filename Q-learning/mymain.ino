#include <ESP32Servo.h> // ESP32Servo by Kevin Harrington, John K. Bennet
#include <Wire.h>
#include <LiquidCrystal_I2C.h> // Adafruit LiquidCrystal by Adafruit
#include <NewPing.h>           // NewPing by Tim Eckel
#include <WiFi.h>
#include <ArduinoOTA.h>
#include <EEPROM.h>
#include <ESPmDNS.h>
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
float gamma = 0.8;          // Discount factor
int state = 0;              // Current state
int goal = 15;              // Goal state
int ang_down = 0;           // Servo down angle
int ang_up = 180;           // Servo up angle
float d_ant = 0;            // Previous distance
bool training_complete = false;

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

void showRewardTable()
{
    Serial.println("Reward Table:");
    for (int i = 0; i < 16; i++)
    {
        Serial.print("State ");
        Serial.print(i);
        Serial.print(": ");
        for (int j = 0; j < 4; j++)
        {
            Serial.print(R[i][j]);
            Serial.print("  ");
        }
        Serial.println();
    }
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

void doTraining()
{
    Serial.println("Starting Q-Learning Training...");
    lcd.clear();
    lcd.print("Training Mode");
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
    
    // Training episodes
    for (int episode = 0; episode < 10; episode++) {
        Serial.print("Episode: ");
        Serial.println(episode + 1);
        
        lcd.clear();
        lcd.print("Episode: ");
        lcd.print(episode + 1);
        
        // Reset to initial state
        state = 0;
        ang_down = 0;
        ang_up = 180;
        servodown.write(ang_down);
        servoup.write(ang_up);
        delay(1000);
        
        while (state != goal) {
            // Choose random valid action for exploration
            int x = random(3);
            int action = pos[state][x];
            
            Serial.print("State: ");
            Serial.print(state);
            Serial.print(", Action: ");
            Serial.print(action);
            
            // Update servo positions based on action
            updateServoPositions(action);
            
            // Calculate next state
            int next_state = getStateFromAngles();
            
            // Measure distance and calculate reward
            float d_new = getDistance();
            if (d_new > 0) {
                float diff = d_new - d_ant;
                
                if (diff >= 1.5) { // Movement threshold
                    float point = map(constrain(diff, 1, 4), 1, 4, 5, 10);
                    R[next_state][action] = point;
                    Serial.print(", Reward: ");
                    Serial.print(point);
                }
                d_ant = d_new;
            }
            
            // Update Q-table using Bellman equation
            float max_q = -10;
            for (int i = 0; i < 4; i++) {
                if (Q[next_state][i] > max_q) {
                    max_q = Q[next_state][i];
                }
            }
            
            Q[state][action] = R[state][action] + gamma * max_q;
            
            Serial.print(", Q-value: ");
            Serial.println(Q[state][action]);
            
            state = next_state;
            
            // Safety check to prevent infinite loops
            if (state >= 15) break;
        }
    }
    
    Serial.println("Training completed!");
    showRewardTable();
    showQTable();
    
    lcd.clear();
    lcd.print("Training Done!");
    delay(2000);
    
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
    
    Serial.println("Executing learned behavior...");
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
    
    while (state != goal) {
        // Choose best action based on Q-table
        float best_q = -10;
        int best_action = 0;
        
        for (int i = 0; i < 4; i++) {
            if (Q[state][i] > best_q) {
                best_q = Q[state][i];
                best_action = i;
            }
        }
        
        Serial.print("State: ");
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
        lcd.print("State: ");
        lcd.print(state);
        lcd.setCursor(0, 1);
        lcd.print("Action: ");
        lcd.print(best_action);
        
        delay(1000);
        
        // Safety check
        if (state >= 15) break;
    }
    
    Serial.println("Goal reached!");
    lcd.clear();
    lcd.print("Goal Reached!");
    delay(2000);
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
    lcd.print("RL Robot ");
    lcd.print(robot_number);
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
    
    // Perform training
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