/*
 * 千岁的外设节点（ESP32 / ESP32-S3，Arduino 核心，不依赖任何第三方库）
 *
 * 她这一侧只走**串口**（USB CDC），不联网——唯一硬边界不变。
 *
 * 输出（每 200 ms 一行，空格分隔）：
 *   Q <ms> <adc0> <adc1> <temp_c_x10>
 *
 * 输入（一行一条命令）：
 *   L <0-255>     LED 亮度（PWM）
 *   P <ms>        闪一下
 *   ?             回一行 H 信息
 *   R             软复位
 *
 * 引脚默认：#define 里改；不确定板子时先用 `?` 与 `L 128` 试。
 */

#if defined(ESP_ARDUINO_VERSION_MAJOR) && ESP_ARDUINO_VERSION_MAJOR >= 3
#define LEDC_NEW_API 1
#else
#define LEDC_NEW_API 0
#endif

#define PIN_LED 2      // 多数 ESP32 开发板；ESP32-S3 常见 48/38，按板改
#define PIN_ADC0 34    // 只做输入；S3 上可能不同
#define PIN_ADC1 35
#define BAUD 115200
#define PERIOD_MS 200

static unsigned long t_last = 0;

void ledWrite(int duty) {
  duty = constrain(duty, 0, 255);
#if LEDC_NEW_API
  static bool attached = false;
  if (!attached) {
    ledcAttach(PIN_LED, 5000, 8);
    attached = true;
  }
  ledcWrite(PIN_LED, duty);
#else
  ledcSetup(0, 5000, 8);
  ledcAttachPin(PIN_LED, 0);
  ledcWrite(0, duty);
#endif
}

void setup() {
  Serial.begin(BAUD);
  pinMode(PIN_LED, OUTPUT);
  ledWrite(0);
  Serial.println("H qiansui-node v1");
}

void loop() {
  // ---- 命令 ----
  if (Serial.available()) {
    String line = Serial.readStringUntil('\n');
    line.trim();
    if (line.length()) {
      char c = line[0];
      if (c == 'L') {
        int v = line.substring(1).toInt();
        ledWrite(v);
        Serial.print("A L "); Serial.println(constrain(v, 0, 255));
      } else if (c == 'P') {
        int ms = line.substring(1).toInt();
        if (ms <= 0) ms = 100;
        ledWrite(255); delay(ms); ledWrite(0);
        Serial.print("A P "); Serial.println(ms);
      } else if (c == '?') {
        Serial.print("H pins led="); Serial.print(PIN_LED);
        Serial.print(" adc="); Serial.print(PIN_ADC0); Serial.print(","); Serial.print(PIN_ADC1);
        Serial.println();
      } else if (c == 'R') {
        Serial.println("A R");
        delay(50);
        ESP.restart();
      } else {
        Serial.print("E unknown "); Serial.println(c);
      }
    }
  }
  // ---- 采样 ----
  unsigned long now = millis();
  if (now - t_last >= PERIOD_MS) {
    t_last = now;
    int a0 = analogRead(PIN_ADC0);
    int a1 = analogRead(PIN_ADC1);
    int t = (int)(temperatureRead() * 10.0);
    Serial.print("Q "); Serial.print(now);
    Serial.print(" "); Serial.print(a0);
    Serial.print(" "); Serial.print(a1);
    Serial.print(" "); Serial.println(t);
  }
}
