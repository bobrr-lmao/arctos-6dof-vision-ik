"""
Trimiterea unghiurilor către brațul real.

Drivere:
  NullDriver   - nu trimite nimic (doar simulare)
  PrintDriver  - afișează unghiurile în consolă de câteva ori pe secundă
  SerialDriver - servo-uri: o linie „J,s1,...,s6” pe portul serial (vezi micropython_servo.py)
  GrblDriver   - motoare pas cu pas comandate de GRBL, de ex. brațul ARCTOS
                 (Arduino Mega + firmware-ul Arctos GRBL, axele X Y Z A B C)

Driverele care mișcă un braț real pornesc OPRITE: în aplicație apeși `e` ca să
trimiți comenzi motoarelor și încă o dată ca să le oprești.
"""
from __future__ import annotations

import time
from typing import List, Optional, Sequence, Tuple

import numpy as np

StatusLine = Tuple[str, str]     # (text, nivel: "ok" | "warn" | "bad" | "dim")


class NullDriver:
    name = "doar simulare"
    clamped = None
    enabled = False

    def send(self, q_rad) -> None:
        pass

    def status_lines(self) -> List[StatusLine]:
        return []

    def close(self) -> None:
        pass


class PrintDriver(NullDriver):
    name = "consola"
    enabled = True

    def __init__(self, joint_names: Sequence[str], rate_hz: float = 5.0):
        self.names = list(joint_names)
        self.period = 1.0 / rate_hz
        self._last = -1e9

    def send(self, q_rad) -> None:
        now = time.monotonic()
        if now - self._last < self.period:
            return
        self._last = now
        parts = (f"{n}={d:+6.1f}" for n, d in zip(self.names, np.degrees(q_rad)))
        print("unghiuri [grade]: " + "  ".join(parts), flush=True)


def _open_serial(port: str, baud: int, serial_module=None):
    if serial_module is None:
        try:
            import serial  # pyserial
        except ImportError as exc:
            raise RuntimeError("Pentru bratul real instaleaza: pip install pyserial") from exc
        serial_module = serial
    try:
        ser = serial_module.Serial(port, baud, timeout=0, write_timeout=0.2)
    except Exception as exc:  # serial.SerialException: port greșit sau ocupat
        raise RuntimeError(f"Nu pot deschide portul {port}: {exc}") from exc
    return ser, getattr(serial_module, "SerialTimeoutException", TimeoutError)


# =============================================================================
# Servo-uri (protocol text simplu)
# =============================================================================
class ServoMap:
    """Conversia unghi IK (radiani, 0 = poziția zero din simulare) -> unghi servo (grade).

    servo = centru + directie * grade(unghi_IK), limitat la [min, max].
    - centru: unghiul servo-ului când articulația e la zero în simulare;
    - directie: +1 sau -1, după cum e montat servo-ul.
    """

    def __init__(self, servo_cfg: dict, n_joints: int):
        self.center = self._take(servo_cfg["center_deg"], n_joints, "center_deg")
        self.direction = self._take(servo_cfg["direction"], n_joints, "direction")
        self.lo = self._take(servo_cfg["min_deg"], n_joints, "min_deg")
        self.hi = self._take(servo_cfg["max_deg"], n_joints, "max_deg")
        self.clamped = np.zeros(n_joints, dtype=bool)

    @staticmethod
    def _take(values, n, key) -> np.ndarray:
        if len(values) < n:
            raise ValueError(f"config.SERVO['{key}'] are {len(values)} valori, bratul are {n} articulatii")
        return np.asarray(values[:n], dtype=float)

    def to_servo_deg(self, q_rad) -> np.ndarray:
        raw = self.center + self.direction * np.degrees(np.asarray(q_rad, dtype=float))
        out = np.clip(raw, self.lo, self.hi)
        self.clamped = np.abs(out - raw) > 1e-6     # servo-ul nu poate urma simularea
        return out


def format_line(servo_deg) -> bytes:
    """Linia trimisă pe serial, de exemplu b'J,90.0,75.5,120.0,90.0,45.0,90.0\\n'."""
    return ("J," + ",".join(f"{a:.1f}" for a in servo_deg) + "\n").encode("ascii")


class SerialDriver(NullDriver):
    """Servo-uri comandate de o placă (Arduino, ESP32, Pico) prin linii „J,s1,...,sn”."""

    name = "servo (serial)"

    def __init__(self, port: str, servo_cfg: dict, n_joints: int, baud: int = 115200,
                 min_change_deg: float = 0.2, startup_delay: float = 2.0, serial_module=None):
        self.map = ServoMap(servo_cfg, n_joints)
        self.period = 1.0 / float(servo_cfg.get("send_rate_hz", 30.0))
        self.min_change = min_change_deg
        self.ser, self._serial_timeout = _open_serial(port, baud, serial_module)
        if startup_delay > 0:
            print(f"[serial] {port} deschis la {baud} baud. Astept {startup_delay:g} s "
                  "(placile Arduino se reseteaza cand se deschide portul)...", flush=True)
            time.sleep(startup_delay)
        self.ser.reset_input_buffer()
        self._last_t = -1e9
        self._last_sent = None
        self.sent_lines = 0
        self.enabled = False

    @property
    def clamped(self):
        return self.map.clamped

    def enable(self):
        self.enabled = True
        return True, "Servo-urile urmaresc simularea", None

    def disable(self) -> None:
        self.enabled = False

    def send(self, q_rad) -> None:
        if not self.enabled:
            return
        now = time.monotonic()
        if now - self._last_t < self.period:
            return
        s = self.map.to_servo_deg(q_rad)
        if self._last_sent is not None and np.max(np.abs(s - self._last_sent)) < self.min_change:
            return
        try:
            self.ser.write(format_line(s))
            self._last_sent, self._last_t = s, now
            self.sent_lines += 1
        except self._serial_timeout:
            pass    # bufferul e plin; trimitem comanda următoare

    def status_lines(self) -> List[StatusLine]:
        if self.enabled:
            return [("Servo: PORNITE  [e] = stop", "ok")]
        return [("Servo: oprite - apasa [e] ca bratul real sa urmareasca", "warn")]

    def close(self) -> None:
        self.ser.close()


# =============================================================================
# Motoare pas cu pas prin GRBL (Arctos)
# =============================================================================
class JointAxisMap:
    """Unghiurile articulațiilor -> valorile axelor din G-code (și invers).

        axe = semn ⊙ (M · q_grade)          q_grade = M⁻¹ · (semn ⊙ axe)

    M (matricea de amestec) permite încheieturi diferențiale: la Arctos, motoarele
    B și C mișcă împreună ultimele două articulații.
    """

    def __init__(self, mix, sign, n_joints: int):
        self.M = np.asarray(mix, dtype=float)
        self.sign = np.asarray(sign, dtype=float)
        if self.M.shape != (n_joints, n_joints) or self.sign.shape != (n_joints,):
            raise ValueError(f"config.GRBL: 'mix' trebuie sa fie {n_joints}x{n_joints} si 'sign' {n_joints} valori")
        if abs(np.linalg.det(self.M)) < 1e-9:
            raise ValueError("config.GRBL['mix'] nu e inversabila")
        self.M_inv = np.linalg.inv(self.M)

    def to_axes(self, q_rad) -> np.ndarray:
        return self.sign * (self.M @ np.degrees(np.asarray(q_rad, dtype=float)))

    def to_joints(self, axes) -> np.ndarray:
        return np.radians(self.M_inv @ (self.sign * np.asarray(axes, dtype=float)))


class GrblDriver(NullDriver):
    """Trimite unghiurile ca mișcări de tip „jog” către GRBL v1.1 (Arduino Mega).

    - Fiecare comandă e `$J=G90 X.. Y.. Z.. A.. B.. C.. F..`: o mișcare absolută în
      coordonatele de lucru (WPos), cu viteza calculată ca să dureze cât perioada de trimitere.
      Jog-urile se pot anula instantaneu (comanda 0x85), spre deosebire de G1.
    - Controlul fluxului: cel mult `max_pending` comenzi neconfirmate („ok”) pe drum, ca
      planificatorul GRBL să conțină puțină mișcare și brațul să răspundă repede.
    - Starea (Idle/Jog/Alarm) și poziția reală (WPos) vin din rapoartele de stare `?`.
    """

    name = "GRBL"
    JOG_CANCEL = b"\x85"

    def __init__(self, port: str, cfg: dict, n_joints: int, baud: int = 115200,
                 set_zero: bool = False, serial_module=None, banner_timeout: float = 4.0):
        self.cfg = cfg
        self.map = JointAxisMap(cfg["mix"], cfg["sign"], n_joints)
        self.axes = cfg.get("axes", "XYZABC")[:n_joints]
        self.period = 1.0 / float(cfg.get("send_rate_hz", 10.0))
        self.status_period = 1.0 / float(cfg.get("status_rate_hz", 5.0))
        self.min_feed = float(cfg.get("min_feed", 30.0))
        self.max_feed = float(cfg.get("max_feed", 1000.0))
        self.min_change = float(cfg.get("min_change_deg", 0.05))
        self.max_pending = int(cfg.get("max_pending", 2))
        self.rx_limit = int(cfg.get("rx_buffer_bytes", 200))
        self.ser, self._serial_timeout = _open_serial(port, baud, serial_module)
        self.port = port
        self.enabled = False
        self.state = "?"              # starea raportată de GRBL
        self.wpos: Optional[np.ndarray] = None
        self._wco = np.zeros(len(self.axes))
        self.pending: List[int] = []  # lungimile liniilor trimise, încă neconfirmate
        self.max_planned = int(cfg.get("max_planned_blocks", 3))
        self._planner_free: Optional[int] = None   # din câmpul Bf al raportului de stare
        self._planner_size = 0
        self._rx = b""
        self._last_send = -1e9
        self._last_status = -1e9
        self._last_axes: Optional[np.ndarray] = None
        self._gripper_cmd: Optional[str] = None
        self.gripper_open = True
        self.last_error = ""
        self.messages: List[str] = []
        self.sent_lines: List[str] = []   # istoricul comenzilor (ultimele 50), util la depanare

        self._wait_for_banner(banner_timeout)
        if set_zero:
            # Poziția actuală devine zero în coordonatele de lucru (brațul trebuie să fie în „home”!)
            self._write_line("G10 L20 P1 " + " ".join(f"{a}0" for a in self.axes))
        self._request_status(force=True)

    # ------------------------------------------------------------------ conexiune
    def _wait_for_banner(self, timeout: float) -> None:
        """Placa Mega se resetează când se deschide portul; așteptăm mesajul „Grbl 1.1…”."""
        t_end = time.monotonic() + timeout
        woke = False
        while time.monotonic() < t_end:
            self.poll()
            if self.state != "?" or any(m.startswith("Grbl") for m in self.messages):
                return
            if not woke and time.monotonic() > t_end - timeout / 2:
                self.ser.write(b"\r\n\r\n")    # placa nu s-a resetat: o „trezim”
                self._request_status(force=True)
                woke = True
            time.sleep(0.02)
        raise RuntimeError(f"GRBL nu raspunde pe {self.port}. Verifica portul, baud rate-ul (115200) "
                           "si ca placa are firmware-ul Arctos GRBL.")

    def _write_line(self, line: str) -> None:
        data = (line + "\n").encode("ascii")
        self.ser.write(data)
        self.pending.append(len(data))
        self.sent_lines = (self.sent_lines + [line])[-50:]

    def _request_status(self, force: bool = False) -> None:
        now = time.monotonic()
        if force or now - self._last_status >= self.status_period:
            self.ser.write(b"?")
            self._last_status = now

    # ------------------------------------------------------------------ răspunsuri
    def poll(self) -> None:
        """Citește tot ce a trimis GRBL și actualizează starea."""
        try:
            n = getattr(self.ser, "in_waiting", 0)
            if n:
                self._rx += self.ser.read(n)
        except Exception as exc:  # cablu scos etc.
            self.last_error = f"conexiune pierduta: {exc}"
            self.enabled = False
            return
        while b"\n" in self._rx:
            raw, self._rx = self._rx.split(b"\n", 1)
            line = raw.decode("ascii", errors="replace").strip()
            if line:
                self._handle(line)

    def _handle(self, line: str) -> None:
        if line == "ok":
            if self.pending:
                self.pending.pop(0)
        elif line.startswith("error"):
            if self.pending:
                self.pending.pop(0)
            self.last_error = f"GRBL {line}" + (f" la '{self.sent_lines[-1]}'" if self.sent_lines else "")
        elif line.startswith("<") and line.endswith(">"):
            self._parse_status(line[1:-1])
        elif line.startswith("ALARM"):
            self.state = "Alarm"
            self.enabled = False
            self.last_error = f"GRBL {line}"
        elif line.startswith("Grbl"):
            # GRBL a pornit sau s-a resetat: tot ce era în curs s-a pierdut
            self.pending.clear()
            self.messages.append(line)
        else:
            self.messages = (self.messages + [line])[-10:]

    def _parse_status(self, body: str) -> None:
        fields = body.split("|")
        self.state = fields[0].split(":")[0]
        mpos = wpos = None
        for f in fields[1:]:
            key, _, val = f.partition(":")
            if key == "Bf":
                # blocuri libere în planificator: știm câtă mișcare e încă în coadă
                free = int(val.split(",")[0])
                self._planner_free = free
                self._planner_size = max(self._planner_size, free)
            elif key in ("MPos", "WPos", "WCO"):
                vals = np.array([float(v) for v in val.split(",")][:len(self.axes)])
                if key == "MPos":
                    mpos = vals
                elif key == "WPos":
                    wpos = vals
                else:
                    self._wco = vals
        if wpos is None and mpos is not None:
            wpos = mpos - self._wco
        if wpos is not None:
            self.wpos = wpos

    # ------------------------------------------------------------------ comenzi
    def joint_estimate(self) -> Optional[np.ndarray]:
        """Unghiurile articulațiilor (rad) calculate din poziția raportată de GRBL."""
        return None if self.wpos is None else self.map.to_joints(self.wpos)

    def enable(self):
        """Pornește trimiterea. Întoarce (ok, mesaj, unghiurile reale ale brațului sau None)."""
        self.poll()
        self._request_status(force=True)
        if self.state == "Alarm":
            return False, "GRBL e in ALARM: deblocheaza cu [u] ($X) sau fa homing ($H)", None
        if self.state not in ("Idle", "Jog") or self.wpos is None:
            return False, f"GRBL nu e pregatit (stare: {self.state}). Mai incearca o data.", None
        self.enabled = True
        self._last_axes = self.wpos.copy()
        return True, "Motoarele urmaresc simularea - [e] opreste", self.joint_estimate()

    def disable(self) -> None:
        self.enabled = False
        self.stop()

    def stop(self) -> None:
        """Anulează imediat mișcarea în curs (jog cancel) și golește coada."""
        try:
            self.ser.write(self.JOG_CANCEL)
        except Exception:  # noqa: BLE001 - la închidere portul poate fi deja pierdut
            pass

    def unlock(self) -> str:
        """Deblochează GRBL după o alarmă ($X). Folosește doar dacă știi unde e brațul!"""
        self._write_line("$X")
        return "Am trimis $X (deblocare). Verifica pozitia bratului inainte de [e]."

    def gripper(self, open_: bool) -> str:
        """Deschide/închide gripperul (servo, comanda M97 din firmware-ul Arctos)."""
        self.gripper_open = open_
        self._gripper_cmd = self.cfg["gripper_open"] if open_ else self.cfg["gripper_close"]
        self.stop()   # comenzile G-code obișnuite nu se pot da în timpul unui jog
        return "Gripper: " + ("deschid" if open_ else "inchid")

    def jog_line(self, axes: np.ndarray, feed: float) -> str:
        words = " ".join(f"{a}{v:.2f}" for a, v in zip(self.axes, axes))
        return f"$J=G90 {words} F{feed:.0f}"

    def send(self, q_rad) -> None:
        self.poll()
        self._request_status()
        if self._gripper_cmd and self.state == "Idle" and not self.pending:
            self._write_line(self._gripper_cmd)
            self._gripper_cmd = None
            self._last_axes = self.wpos.copy() if self.wpos is not None else self._last_axes
            return
        if not self.enabled or self._gripper_cmd or self.state not in ("Idle", "Jog"):
            return
        now = time.monotonic()
        if now - self._last_send < self.period or len(self.pending) >= self.max_pending:
            return
        if self._planner_free is not None and self._planner_size - self._planner_free > self.max_planned:
            return      # brațul real e în urmă: nu mai adăugăm mișcare în coadă
        axes = self.map.to_axes(q_rad)
        delta = axes - (self._last_axes if self._last_axes is not None else axes)
        if self._last_axes is not None and np.max(np.abs(delta)) < self.min_change:
            return
        # Viteza vectorială (unități/minut) ca mișcarea să dureze aproximativ o perioadă;
        # GRBL o reduce oricum dacă depășește viteza maximă a vreunei axe ($110-$115).
        feed = float(np.clip(np.linalg.norm(delta) / max(self.period, 0.02) * 60.0 * 1.1,
                             self.min_feed, self.max_feed))
        line = self.jog_line(axes, feed)
        if sum(self.pending) + len(line) + 1 > self.rx_limit:
            return
        try:
            self._write_line(line)
        except self._serial_timeout:
            return
        self._last_axes = axes
        self._last_send = now

    # ------------------------------------------------------------------ afișare
    def status_lines(self) -> List[StatusLine]:
        lines: List[StatusLine] = []
        level = {"Idle": "ok", "Jog": "ok", "Alarm": "bad"}.get(self.state, "warn")
        pos = ""
        if self.wpos is not None:
            pos = "  " + " ".join(f"{a}{v:.1f}" for a, v in zip(self.axes, self.wpos))
        lines.append((f"GRBL {self.state}{pos}", level))
        if self.enabled:
            lines.append(("Motoare: PORNITE  [e] = stop   [g] = gripper", "ok"))
        elif self.state == "Alarm":
            lines.append(("Motoare: ALARM - [u] deblocheaza ($X)", "bad"))
        else:
            lines.append(("Motoare: oprite - apasa [e] ca bratul real sa urmareasca", "warn"))
        if self.last_error:
            lines.append((self.last_error[:70], "bad"))
        return lines

    def close(self) -> None:
        self.stop()
        try:
            self.ser.close()
        except Exception:  # noqa: BLE001
            pass
