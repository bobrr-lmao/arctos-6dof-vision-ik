"""Teste pentru driverul GRBL (brațul Arctos), cu un GRBL simulat pe un port serial fals."""
import os
import re
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

import config  # noqa: E402
import main  # noqa: E402
from fake_grbl import make_serial_module  # noqa: E402
from robot_driver import GrblDriver, JointAxisMap  # noqa: E402


def connect(**kwargs):
    mod = make_serial_module(**{k: v for k, v in kwargs.items() if k in ("alarm", "mpos", "speed_scale")})
    drv = GrblDriver("FAKE", config.GRBL, 6, serial_module=mod, banner_timeout=1.0,
                     set_zero=kwargs.get("set_zero", False))
    drv.period = 0.0                       # în teste trimitem la fiecare apel
    return drv, mod.last


def wait_status(drv, cond, timeout=2.0):
    t_end = time.monotonic() + timeout
    while time.monotonic() < t_end:
        drv._request_status(force=True)
        drv.poll()
        if cond():
            return True
        time.sleep(0.01)
    return False


def jog_lines(grbl):
    return [line for line in grbl.lines if line.startswith("$J=")]


def test_axis_mapping_matches_official_arctos_gui():
    m = JointAxisMap(config.GRBL["mix"], config.GRBL["sign"], 6)
    q = np.radians([10, 20, 30, 40, 50, 70])
    axes = m.to_axes(q)
    # X=J1, Y=J2, Z=J3, A=J4, B=(J6-J5)/2, C=(J5+J6)/2  (ca în rosjog.py din Arctos GUI)
    assert np.allclose(axes, [10, 20, 30, 40, (70 - 50) / 2, (50 + 70) / 2])
    assert np.allclose(m.to_joints(axes), q)


def test_connect_and_motors_off_by_default():
    drv, grbl = connect()
    assert wait_status(drv, lambda: drv.state == "Idle" and drv.wpos is not None)
    drv.send(np.radians([10, 0, 0, 0, 0, 0]))
    assert jog_lines(grbl) == []                  # fără [e], nimic nu pleacă spre motoare


def test_enable_then_jog_follows_target():
    drv, grbl = connect()
    assert wait_status(drv, lambda: drv.wpos is not None)
    ok, msg, q_real = drv.enable()
    assert ok and np.allclose(q_real, 0)
    q = np.radians([5, -3, 4, 2, 6, -8])
    drv.send(q)
    line = jog_lines(grbl)[-1]
    words = dict(re.findall(r"([A-Z])(-?\d+\.\d+)", line))
    assert line.startswith("$J=G90 ")
    assert np.allclose([float(words[a]) for a in "XYZABC"], drv.map.to_axes(q), atol=0.006)
    assert config.GRBL["min_feed"] <= float(re.search(r"F(\d+)", line).group(1)) <= config.GRBL["max_feed"]
    assert wait_status(drv, lambda: drv.state == "Idle" and np.allclose(drv.joint_estimate(), q, atol=1e-3))


def test_flow_control_limits_pending_commands():
    drv, grbl = connect()
    wait_status(drv, lambda: drv.wpos is not None)
    drv.enable()
    # Cât timp nu citim răspunsurile, nu vin confirmări („ok”): oprim citirea înlocuind poll
    real_poll, drv.poll = drv.poll, (lambda: None)
    for k in range(10):
        drv.send(np.radians([k + 1.0, 0, 0, 0, 0, 0]))
    assert len(jog_lines(grbl)) == config.GRBL["max_pending"]
    drv.poll = real_poll
    drv.poll()
    drv.send(np.radians([20.0, 0, 0, 0, 0, 0]))
    assert len(jog_lines(grbl)) == config.GRBL["max_pending"] + 1


def test_disable_sends_jog_cancel():
    drv, grbl = connect()
    wait_status(drv, lambda: drv.wpos is not None)
    drv.enable()
    drv.send(np.radians([30, 0, 0, 0, 0, 0]))
    drv.disable()
    assert "jog_cancel" in grbl.realtime and not drv.enabled
    n = len(jog_lines(grbl))
    drv.send(np.radians([40, 0, 0, 0, 0, 0]))
    assert len(jog_lines(grbl)) == n


def test_alarm_blocks_motion_until_unlock():
    drv, grbl = connect(alarm=True)
    assert wait_status(drv, lambda: drv.state == "Alarm")
    ok, msg, _ = drv.enable()
    assert not ok and "ALARM" in msg
    drv.unlock()
    assert wait_status(drv, lambda: drv.state == "Idle")
    assert drv.enable()[0]


def test_gripper_waits_for_idle():
    drv, grbl = connect(speed_scale=0.05)        # mișcări lente: GRBL e în Jog
    wait_status(drv, lambda: drv.wpos is not None)
    drv.enable()
    drv.send(np.radians([40, 0, 0, 0, 0, 0]))
    drv.gripper(False)
    assert "jog_cancel" in grbl.realtime
    assert wait_status(drv, lambda: drv.state == "Idle")
    drv.send(np.radians([40, 0, 0, 0, 0, 0]))
    assert grbl.lines[-1] == config.GRBL["gripper_close"]


def test_set_zero_makes_current_pose_home():
    drv, grbl = connect(mpos=[12, -5, 3, 0, 1, 2], set_zero=True)
    assert any(line.startswith("G10 L20 P1") for line in grbl.lines)
    assert wait_status(drv, lambda: drv.wpos is not None and np.allclose(drv.wpos, 0, atol=1e-6))


def test_app_drives_arctos_through_grbl():
    """Aplicația completă: demo + IK + driver GRBL; brațul „real” urmează simularea."""
    mod = make_serial_module()
    old = sys.modules.get("serial")
    sys.modules["serial"] = mod
    try:
        app = main.App(main.parse_args(["--demo", "--headless", "--robot", "arctos", "--grbl", "FAKE"]))
        app.handle_key(ord("e"))
        assert app.driver.enabled
        q_seen = []
        for _ in range(150):
            ok, frame = app.cap.read()
            app.step(frame, app.cap.time, 1 / 30)
            time.sleep(0.004)
            q_seen.append(app.q_cmd.copy())
        grbl = mod.last
        assert len(jog_lines(grbl)) > 10
        app.handle_key(ord("e"))                   # oprire
        assert not app.driver.enabled and "jog_cancel" in grbl.realtime
        wait_status(app.driver, lambda: app.driver.state == "Idle")
        # poziția raportată de GRBL corespunde unei poze recente din simulare
        q_real = app.driver.joint_estimate()
        assert min(np.max(np.abs(q_real - q))for q in q_seen[-40:]) < np.radians(2.0)
    finally:
        if old is None:
            sys.modules.pop("serial", None)
        else:
            sys.modules["serial"] = old
