/*
  ESP32 PSU Current Monitor
  Author: Siddharth Pushkar
  Hardware: ACS712 30A sensor on GPIO34 via 10K+10K voltage divider
  Baud: 115200
*/


const int   ACS_PIN     = 34;      // ADC input pin
const float SENSITIVITY = 66.0;    // ACS712-30A: 66 mV/A
const float V_REF       = 3.3;     // ESP32 ADC reference voltage
const int   ADC_MAX     = 4095;    // 12-bit ADC
const float MIDPOINT    = 4.87;    // Measured zero-current voltage (actual)
                                   // Run calibration sketch first if this needs updating
const int   SAMPLES     = 1000;    // Samples to average per reading

void setup() {
  Serial.begin(115200);
  delay(500);
  Serial.println("ESP32 PSU Current Monitor — Starting...");
}

void loop() {
  // Average multiple ADC samples to reduce noise
  long sum = 0;
  for (int i = 0; i < SAMPLES; i++) {
    sum += analogRead(ACS_PIN);
    delayMicroseconds(100);
  }

  float avg_raw    = (float)sum / SAMPLES;
  float voltage    = (avg_raw / ADC_MAX) * V_REF;   // voltage at GPIO34
  float actual_v   = voltage * 2.0;                  // undo voltage divider
  float current    = (actual_v - MIDPOINT) / (SENSITIVITY / 1000.0);

  Serial.print("Current: ");
  Serial.print(current, 2);
  Serial.println(" A");

  delay(1000);  // one reading per second
}
