#pragma once

// rightSteps / leftSteps は STS3032 の steps/s（±7000）。正が前進、0 が停止。
// バスへ出す直前の符号は motors.cpp が付ける。
int setMotorSpeed(int rightSteps, int leftSteps);
void motorsSetup();
void motorsLoop();
