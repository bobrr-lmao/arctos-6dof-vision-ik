"""Teste pentru tot lanțul: cameră sintetică -> detecție -> IK -> comanda brațului."""
import csv
import os
import sys
import tempfile
import time
import types

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config  # noqa: E402
import main  # noqa: E402
from robot_driver import ServoMap, SerialDriver, format_line  # noqa: E402
from transforms import inv_T, look_at, make_T, rotation_angle  # noqa: E402


def run_app(argv, frames):
    app = main.App(main.parse_args(["--demo", "--headless"] + argv))
    tip_err = []
    for i in range(frames):
        ok, frame = app.cap.read()
        app.step(frame, app.cap.time, 1 / 30)
        if i > 30:
            T = app.cap.last_pose.copy()
            T[:3, 3] *= app.scale
            goal, _ = main.compute_goal(app.T_world_cam @ T, app.detector_kind == "aruco",
                                        app.mode, app.tcfg)
            tip_err.append(np.linalg.norm(app.robot.fk(app.q_cmd)[:3, 3] - goal[:3, 3]))
    return app, np.array(tip_err)


def test_end_to_end_marker_tracking():
    for robot in config.ROBOTS:
        app, err = run_app(["--robot", robot], 450)
        assert app.stats["ik_ok"] >= 0.9 * app.stats["ik_apeluri"]
        err = err[120:]           # după ce brațul a ajuns prima dată la țintă (cele lente au nevoie de timp)
        assert np.mean(err) < 0.020, f"{robot}: eroare medie {np.mean(err) * 1000:.1f} mm"


def test_end_to_end_ball_on_table():
    app, err = run_app(["--detector", "color"], 450)
    assert app.stats["cadre_cu_tinta"] == 450
    assert np.mean(err[120:]) < 0.015
    # gripperul e întors în jos spre minge
    assert app.robot.fk(app.q_cmd)[:3, 2] @ np.array([0, 0, -1.0]) > np.cos(np.radians(5))


def test_base_marker_finds_camera_pose():
    app = main.App(main.parse_args(["--demo", "--headless", "--base-marker-id", "0"]))
    T_true = look_at((0.0, 0.15, 0.30), (0.35, -0.05, 0.05))          # camera mutată
    app.cap.static_markers.clear()
    app.cap.add_static_marker(0, inv_T(T_true) @ app.T_world_basemarker, config.BASE_MARKER["size"])
    app.cap.set_target("none")              # doar markerul de bază e în imagine
    for _ in range(90):
        ok, frame = app.cap.read()
        app.step(frame, app.cap.time, 1 / 30)
    assert app.base_seen
    assert np.linalg.norm(app.T_world_cam[:3, 3] - T_true[:3, 3]) < 0.01
    assert rotation_angle(app.T_world_cam[:3, :3], T_true[:3, :3]) < np.radians(1.5)


def test_arm_holds_position_when_target_lost():
    app = main.App(main.parse_args(["--demo", "--headless", "--robot", "desktop6"]))
    for _ in range(60):
        ok, frame = app.cap.read()
        app.step(frame, app.cap.time, 1 / 30)
    app.cap.set_target("none")
    qs = []
    for _ in range(45):            # brațul termină mișcarea începută, apoi se oprește
        ok, frame = app.cap.read()
        app.step(frame, app.cap.time, 1 / 30)
        qs.append(app.q_cmd.copy())
    assert np.allclose(qs[-1], qs[-15])                 # brațul stă pe loc
    assert not app.robot.below_table(app.q_cmd)


def test_compute_goal_stays_above_table():
    T = make_T(p=(0.2, 0.0, -0.05))                     # obiect „sub” masă (zgomot)
    goal, mode = main.compute_goal(T, False, "pose", config.TRACKING)
    assert goal[2, 3] >= config.TRACKING["table_z"] + config.TRACKING["min_height"] - 1e-12
    assert mode == "axis"


def test_cli_with_csv_log():
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "unghiuri.csv")
        assert main.main(["--demo", "--headless", "--frames", "40", "--log-csv", path]) == 0
        with open(path, encoding="utf-8") as f:
            rows = list(csv.reader(f))
        assert len(rows) == 41 and rows[0][0] == "t_s" and len(rows[1]) == len(rows[0])


def test_servo_mapping_and_serial_driver():
    m = ServoMap(config.SERVO, 6)
    s = m.to_servo_deg(np.radians([0, 45, -30, 100, 0, 0]))
    assert np.allclose(s, [90, 135, 60, 180, 90, 90]) and m.clamped.tolist() == [0, 0, 0, 1, 0, 0]
    assert format_line([90, 75.5, 120]) == b"J,90.0,75.5,120.0\n"

    class FakeSerial:
        def __init__(self, port, baud, timeout=0, write_timeout=0.05):
            self.lines = []

        def write(self, data):
            self.lines.append(data)

        def reset_input_buffer(self):
            pass

        def close(self):
            pass

    fake = types.ModuleType("serial")
    fake.Serial = FakeSerial
    fake.SerialTimeoutException = type("SerialTimeoutException", (Exception,), {})
    old = sys.modules.get("serial")
    sys.modules["serial"] = fake
    try:
        drv = SerialDriver("FAKE", config.SERVO, 6, startup_delay=0)
        drv.send(np.zeros(6))
        assert drv.ser.lines == []                          # pornește oprit: fără [e] nu trimite
        drv.enable()
        drv.send(np.zeros(6))
        drv.send(np.radians([10, 0, 0, 0, 0, 0]))          # prea repede: e sărită
        time.sleep(1.1 / config.SERVO["send_rate_hz"])
        drv.send(np.radians([10, 0, 0, 0, 0, 0]))
        assert drv.ser.lines == [b"J,90.0,90.0,90.0,90.0,90.0,90.0\n",
                                 b"J,100.0,90.0,90.0,90.0,90.0,90.0\n"]
    finally:
        if old is None:
            sys.modules.pop("serial", None)
        else:
            sys.modules["serial"] = old


def test_micropython_receiver_protocol():
    """Liniile trimise de SerialDriver sunt înțelese corect de receptorul MicroPython."""
    import micropython_servo as mp
    line = format_line([0.0, 90.0, 180.0, 45.0, 135.0, 90.0]).decode("ascii")
    assert mp.parse_line(line) == [0.0, 90.0, 180.0, 45.0, 135.0, 90.0]
    assert mp.parse_line("gunoi\n") is None and mp.parse_line("J,1,x\n") is None
    assert mp.angle_to_duty_u16(0) == int(500 * 65535 / 20000)      # 0.5 ms
    assert mp.angle_to_duty_u16(180) == int(2500 * 65535 / 20000)   # 2.5 ms
    assert mp.angle_to_duty_u16(250) == mp.angle_to_duty_u16(180)   # limitat

    class FakePWM:
        def __init__(self, pin):
            self.duty = None

        def freq(self, hz):
            assert hz == 50

        def duty_u16(self, value):
            self.duty = value

    mp.PWM, mp.Pin = FakePWM, (lambda n: n)
    servos = mp.make_servos([0, 1])
    mp.apply(servos, [90.0, 180.0])
    assert [s.duty for s in servos] == [mp.angle_to_duty_u16(90), mp.angle_to_duty_u16(180)]
