"""Un GRBL v1.1 simulat (6 axe), cu interfața unui port serial pyserial.

Imită ce face firmware-ul pe Arduino Mega: mesajul de pornire, răspunsurile ok/error,
rapoartele de stare la '?', jog-urile $J= (executate în ordine, la viteza cerută),
anularea jog-ului (0x85), alarma și deblocarea $X, G10 L20 și comanda M97 a gripperului.
"""
import re
import time
import types

import numpy as np


class FakeGrbl:
    AXES = "XYZABC"
    PLANNER = 35

    def __init__(self, port=None, baud=115200, timeout=0, write_timeout=None, alarm=False,
                 mpos=None, speed_scale=1.0):
        self.out = b"\r\nGrbl 1.1t ['$' for help]\r\n"
        self.inbuf = b""
        self.mpos = np.zeros(6) if mpos is None else np.asarray(mpos, dtype=float)
        self.wco = np.zeros(6)
        self.queue = []              # (țintă MPos, viteză unități/min)
        self.alarm = alarm
        self.lines = []              # tot ce a primit, linie cu linie
        self.realtime = []           # comenzile de un caracter primite
        self.speed_scale = speed_scale
        self._t = time.monotonic()
        self._reports = 0
        self.closed = False

    # ---------------------------------------------------------------- pyserial
    @property
    def in_waiting(self):
        self._advance()
        return len(self.out)

    def read(self, n=1):
        data, self.out = self.out[:n], self.out[n:]
        return data

    def write(self, data):
        for byte in data:
            ch = bytes([byte])
            if ch == b"?":
                self.realtime.append("?")
                self._advance()
                self._status()
            elif byte == 0x85:
                self.realtime.append("jog_cancel")
                self.queue.clear()               # oprește și golește coada de jog-uri
            elif ch == b"\n":
                line = self.inbuf.decode().strip()
                self.inbuf = b""
                self._line(line)
            elif ch != b"\r":
                self.inbuf += ch
        return len(data)

    def reset_input_buffer(self):
        self.out = b""

    def close(self):
        self.closed = True

    # ---------------------------------------------------------------- GRBL
    @property
    def state(self):
        if self.alarm:
            return "Alarm"
        return "Jog" if self.queue else "Idle"

    def _advance(self):
        now = time.monotonic()
        dt, self._t = now - self._t, now
        while self.queue and dt > 0:
            target, feed = self.queue[0]
            d = target - self.mpos
            dist = float(np.linalg.norm(d))
            step = feed * self.speed_scale / 60.0 * dt
            if step >= dist:
                self.mpos = target.copy()
                self.queue.pop(0)
                dt -= dist / (feed * self.speed_scale / 60.0) if feed > 0 else dt
            else:
                self.mpos = self.mpos + d / dist * step
                dt = 0

    def _status(self):
        self._reports += 1
        fmt = lambda v: ",".join(f"{x:.3f}" for x in v)  # noqa: E731
        s = f"<{self.state}|MPos:{fmt(self.mpos)}|Bf:{self.PLANNER - len(self.queue)},254|FS:0,0"
        if self._reports % 10 == 1:
            s += f"|WCO:{fmt(self.wco)}"
        self.out += (s + ">\r\n").encode()

    def _reply(self, text):
        self.out += (text + "\r\n").encode()

    def _line(self, line):
        if not line:
            self._reply("ok")
            return
        self.lines.append(line)
        if line == "$X":
            self.alarm = False
            self._reply("[MSG:Caution: Unlocked]")
            self._reply("ok")
            return
        if self.alarm:
            self._reply("error:9")       # comenzi blocate în alarmă
            return
        if line.startswith("$J="):
            words = dict(re.findall(r"([A-Z])(-?\d+\.?\d*)", line[3:]))
            if "F" not in words:
                self._reply("error:22")
                return
            target = self.mpos.copy() if not self.queue else self.queue[-1][0].copy()
            for i, a in enumerate(self.AXES):
                if a in words:
                    target[i] = float(words[a]) + self.wco[i]     # G90 = coordonate de lucru
            self.queue.append((target, float(words["F"])))
            self._reply("ok")
            return
        if line.startswith("G10 L20 P1"):
            words = dict(re.findall(r"([A-Z])(-?\d+\.?\d*)", line[len("G10 L20 P1"):]))
            for i, a in enumerate(self.AXES):
                if a in words:
                    self.wco[i] = self.mpos[i] - float(words[a])
            self._reply("ok")
            return
        if self.queue:
            self._reply("error:8")       # nu se amestecă G-code cu jog-uri în curs
            return
        self._reply("ok")


def make_serial_module(**kwargs):
    """Un modul „serial” fals; ultimul port deschis e în modul.last."""
    mod = types.ModuleType("serial")

    def Serial(port, baud, timeout=0, write_timeout=None):  # noqa: N802 - ca în pyserial
        mod.last = FakeGrbl(port, baud, timeout, write_timeout, **kwargs)
        return mod.last

    mod.Serial = Serial
    mod.SerialTimeoutException = type("SerialTimeoutException", (Exception,), {})
    return mod
