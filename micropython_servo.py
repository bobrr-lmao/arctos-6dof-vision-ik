"""
Receptorul de pe brațul real, în MicroPython (Raspberry Pi Pico, Pico W sau ESP32).

Placa primește pe USB linii de forma
    J,90.0,75.5,120.0,90.0,45.0,90.0
trimise de  python main.py --serial PORT  și mută cele 6 servo-uri.

Instalare:
  1. pune MicroPython pe placă (https://micropython.org/download/);
  2. deschide acest fișier în Thonny, schimbă SERVO_PINS dacă e nevoie și salvează-l
     pe placă cu numele main.py (pornește singur la alimentare);
  3. închide Thonny (portul serial trebuie să fie liber) și rulează pe calculator:
         python main.py --serial COM5          (Windows)
         python main.py --serial /dev/ttyACM0  (Linux)

Cablaj: semnalul fiecărui servo la un pin din SERVO_PINS. Servo-urile se alimentează
dintr-o sursă separată de 5-6 V (minim 2-3 A pentru 6 servo-uri), NU din placă;
GND-ul sursei se leagă la GND-ul plăcii.
"""
import sys

try:
    from machine import PWM, Pin
except ImportError:          # rulat pe calculator (de ex. în teste)
    PWM = Pin = None

SERVO_PINS = [0, 1, 2, 3, 4, 5]    # GPIO-urile la care sunt legate servo-urile J1..J6
MIN_US, MAX_US = 500, 2500         # lățimea pulsului la 0° și la 180° (vezi fișa servo-ului)
PERIOD_US = 20000                  # 50 Hz, standard pentru servo-uri


def angle_to_duty_u16(deg):
    """Unghi (0-180°) -> factor de umplere pe 16 biți pentru PWM la 50 Hz."""
    deg = min(180.0, max(0.0, deg))
    pulse_us = MIN_US + (MAX_US - MIN_US) * deg / 180.0
    return int(pulse_us * 65535 / PERIOD_US)


def parse_line(line):
    """'J,90,75.5,...' -> [90.0, 75.5, ...] sau None dacă linia nu e validă."""
    parts = line.strip().split(",")
    if len(parts) < 2 or parts[0] != "J":
        return None
    try:
        return [float(p) for p in parts[1:]]
    except ValueError:
        return None


def make_servos(pins):
    servos = []
    for pin in pins:
        pwm = PWM(Pin(pin))
        pwm.freq(50)
        servos.append(pwm)
    return servos


def apply(servos, angles):
    for pwm, deg in zip(servos, angles):
        pwm.duty_u16(angle_to_duty_u16(deg))


def run():
    servos = make_servos(SERVO_PINS)
    apply(servos, [90.0] * len(servos))     # poziția de mijloc la pornire
    while True:
        line = sys.stdin.readline()
        angles = parse_line(line) if line else None
        if angles:
            apply(servos, angles)


if __name__ == "__main__":
    run()
