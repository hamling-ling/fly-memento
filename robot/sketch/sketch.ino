// 車輪だけ。STS3032 を Serial1（D0/D1）のサーボバスで回す。
// 罰ボタンは Linux 側のウェブ画面にある。

#include <Arduino_RouterBridge.h>

#include "motors.h"

void setup() {
    Monitor.begin(115200);
    delay(100);
    motorsSetup();
    Bridge.begin();
    Bridge.provide("setMotorSpeed", setMotorSpeed);
    Monitor.println("Motor ready");
}

void loop() {
    motorsLoop();
}
