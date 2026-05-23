/*
  ESP32-S3-DevKitC-1  —  VISION HID Mouse Controller
  =====================================================

  TWO CABLES to your PC:
    COM port  (USB-UART bridge)  →  Python sends "dx,dy\n" commands here
    USB port  (native USB-OTG)   →  Appears as HID Mouse, moves the cursor

  Arduino IDE Settings (Tools menu):
    Board:              ESP32S3 Dev Module
    USB CDC On Boot:    Disabled          ← IMPORTANT: must be Disabled
    USB DFU On Boot:    Disabled
    Upload Mode:        UART0 / Hardware CDC
    Upload Speed:       921600
    USB Mode:           USB-OTG (TinyUSB)
    Partition Scheme:   Default 4MB with spiffs
    PSRAM:              OPI PSRAM          ← if your board has PSRAM

  Wiring / Connection:
    1. Flash via COM port (UART0) — Arduino IDE uploads here normally
    2. After flashing, plug a second cable into the USB port
    3. PC sees:
         COM port  → serial input  (Python script)
         HID Mouse → cursor moves  (USB-OTG)

  Protocol (sent from Python over COM port, 115200 baud):
    "dx,dy\n"   — move mouse by dx pixels horizontally, dy vertically
    Values clamped to [-127, 127] per HID report

  Example:
    Python sends:  "-5,12\n"
    ESP32 moves:   mouse left 5, down 12
*/

#include "USB.h"
#include "USBHIDMouse.h"

USBHIDMouse Mouse;

// LED pin on DevKitC-1 (GPIO 38 on older boards, GPIO 48 on newer)
// Change to 48 if your board LED doesn't blink
#define LED_PIN 48

void setup() {
  pinMode(LED_PIN, OUTPUT);
  digitalWrite(LED_PIN, LOW);

  // UART0 serial — receives commands from Python via COM port
  // USB CDC On Boot must be DISABLED for Serial to map to UART0
  Serial0.begin(115200);

  // USB-OTG — HID Mouse device on the USB port
  USB.manufacturerName("VISION");
  USB.productName("VISION HID Mouse");
  Mouse.begin();
  USB.begin();

  // Blink LED 3x to signal ready
  for (int i = 0; i < 3; i++) {
    digitalWrite(LED_PIN, HIGH);
    delay(150);
    digitalWrite(LED_PIN, LOW);
    delay(150);
  }

  Serial0.println("VISION HID ready. Send: dx,dy");
}

void loop() {
  if (Serial0.available() > 0) {
    String line = Serial0.readStringUntil('\n');
    line.trim();

    if (line.length() == 0) return;

    int commaIdx = line.indexOf(',');
    if (commaIdx > 0) {
      int dx = line.substring(0, commaIdx).toInt();
      int dy = line.substring(commaIdx + 1).toInt();

      // Clamp to signed 8-bit HID range [-127, 127]
      dx = constrain(dx, -127, 127);
      dy = constrain(dy, -127, 127);

      Mouse.move((int8_t)dx, (int8_t)dy, 0);

      // Brief LED flash to confirm command received
      digitalWrite(LED_PIN, HIGH);
      delay(1);
      digitalWrite(LED_PIN, LOW);
    }
  }
}