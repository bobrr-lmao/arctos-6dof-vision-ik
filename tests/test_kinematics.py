"""Teste pentru transformări, cinematica directă, Jacobian și cinematica inversă."""
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config  # noqa: E402
from kinematics import (IKSolver, Joint, RobotArm, UrdfJoint, load_urdf_chain,  # noqa: E402
                        rate_limit)
from transforms import (R_from_rotvec, make_T, rot_x, rotation_angle,  # noqa: E402
                        rotvec_between_vectors, rotvec_from_R)


def robots():
    return [RobotArm.from_config(n, c) for n, c in config.ROBOTS.items()]


def numeric_jacobian(robot, q, h=1e-6):
    T0 = robot.fk(q)
    J = np.zeros((6, robot.n))
    for i in range(robot.n):
        dq = np.zeros(robot.n)
        dq[i] = h
        T1 = robot.fk(q + dq)
        J[:3, i] = (T1[:3, 3] - T0[:3, 3]) / h
        J[3:, i] = rotvec_from_R(T1[:3, :3] @ T0[:3, :3].T) / h
    return J


def test_rotvec_roundtrip():
    rng = np.random.default_rng(1)
    vecs = [rng.normal(size=3) for _ in range(200)]
    vecs += [np.array([1e-9, 0, 0]), np.array([0, 0, np.pi - 1e-6]), np.array([np.pi, 0, 0]),
             np.array([0, 1, 1]) / np.sqrt(2) * (np.pi - 1e-4)]
    for w in vecs:
        R = R_from_rotvec(w)
        assert np.allclose(R @ R.T, np.eye(3), atol=1e-9)
        R2 = R_from_rotvec(rotvec_from_R(R))
        assert rotation_angle(R, R2) < 1e-6


def test_rotvec_between_vectors():
    rng = np.random.default_rng(2)
    for _ in range(100):
        a, b = rng.normal(size=3), rng.normal(size=3)
        w = rotvec_between_vectors(a, b)
        assert np.allclose(R_from_rotvec(w) @ (a / np.linalg.norm(a)), b / np.linalg.norm(b), atol=1e-9)
    w = rotvec_between_vectors([0, 0, 1], [0, 0, -1])        # direcții opuse
    assert np.allclose(R_from_rotvec(w) @ [0, 0, 1], [0, 0, -1], atol=1e-9)


def test_fk_home_desktop6():
    rob = RobotArm.from_config("desktop6", config.ROBOTS["desktop6"])
    T = rob.fk(rob.q_home)
    # Brațul „în L”: umărul vertical, antebrațul orizontal, gripperul în jos.
    assert np.allclose(T[:3, 3], [0.15, 0.0, 0.14], atol=1e-9)
    assert np.allclose(T[:3, 2], [0, 0, -1], atol=1e-9)


def test_jacobian_matches_finite_differences():
    rng = np.random.default_rng(3)
    for rob in robots():
        for _ in range(5):
            q = rob.random_q(rng)
            assert np.abs(rob.jacobian(q) - numeric_jacobian(rob, q)).max() < 1e-5


def test_modified_dh_matches_standard():
    """Același UR5, descris în convenția Craig (modified DH), trebuie să dea aceeași FK."""
    std = RobotArm.from_config("ur5", config.ROBOTS["ur5"])
    joints, prev_a, prev_alpha = [], 0.0, 0.0
    for j in std.joints:
        joints.append(Joint(j.name, prev_a, prev_alpha, j.d, j.offset, j.q_min, j.q_max))
        prev_a, prev_alpha = j.a, j.alpha
    T_tool = make_T(rot_x(prev_alpha), (prev_a, 0, 0)) @ std.T_tool   # ultimul Tx(a)·Rx(α)
    mod = RobotArm("ur5_craig", joints, "modified", T_base=std.T_base, T_tool=T_tool)
    rng = np.random.default_rng(4)
    for _ in range(20):
        q = std.random_q(rng)
        assert np.allclose(std.fk(q), mod.fk(q), atol=1e-9)
        assert np.abs(mod.jacobian(q) - numeric_jacobian(mod, q)).max() < 1e-5


def test_ik_reaches_random_poses():
    rng = np.random.default_rng(5)
    for rob in robots():
        ik = IKSolver(rob, seed=1, time_budget_ms=500)   # verificăm corectitudinea, nu viteza
        ok = 0
        for _ in range(60):
            T = rob.fk(rob.random_q(rng))
            r = ik.solve(T, rob.q_home, "pose")
            assert np.all(r.q >= rob.lower - 1e-9) and np.all(r.q <= rob.upper + 1e-9)
            if r.success:
                ok += 1
                T2 = rob.fk(r.q)
                assert np.linalg.norm(T2[:3, 3] - T[:3, 3]) < 1e-3
                assert rotation_angle(T2[:3, :3], T[:3, :3]) < np.radians(1.0)
        assert ok >= 54, f"{rob.name}: doar {ok}/60 poze rezolvate"


def test_ik_tracking_is_continuous():
    """O țintă care se mișcă lin trebuie să dea unghiuri care se schimbă lin."""
    for rob in robots():
        ik = IKSolver(rob)
        q_path = rob.q_home + np.radians(10) * np.sin(np.linspace(0, 2 * np.pi, 120))[:, None] * \
            np.array([1.0, 0.5, -0.7, 1.2, 0.8, -1.0])
        q = rob.q_home.copy()
        for q_true in q_path:
            r = ik.solve(rob.fk(q_true), q, "pose")
            assert r.success
            assert np.max(np.abs(r.q - q)) < np.radians(5.0)
            q = r.q


def test_ik_unreachable_target_fails_fast():
    for rob in robots():
        ik = IKSolver(rob, time_budget_ms=25.0)
        T = make_T(p=(3.0, 0.0, 0.5))
        t0 = time.perf_counter()
        r = ik.solve(T, rob.q_home, "position")
        assert not r.success and not r.reachable
        assert r.note
        assert (time.perf_counter() - t0) < 0.5


def test_ik_axis_and_position_modes():
    rob = RobotArm.from_config("desktop6", config.ROBOTS["desktop6"])
    ik = IKSolver(rob)
    goal = make_T(np.diag([1.0, -1.0, -1.0]), (0.22, 0.05, 0.05))   # gripper în jos
    r = ik.solve(goal, rob.q_home, "axis")
    T = rob.fk(r.q)
    assert r.success
    assert np.linalg.norm(T[:3, 3] - goal[:3, 3]) < 1e-3
    assert T[:3, 2] @ np.array([0, 0, -1.0]) > np.cos(np.radians(1.0))
    r = ik.solve(make_T(p=(0.2, -0.1, 0.2)), rob.q_home, "position")
    assert r.success and np.linalg.norm(rob.fk(r.q)[:3, 3] - [0.2, -0.1, 0.2]) < 1e-3


def test_ik_respects_validity_check():
    """is_valid poate interzice anumite soluții (aici: cele cu J1 > 0)."""
    rob = RobotArm.from_config("desktop6", config.ROBOTS["desktop6"])
    ik = IKSolver(rob, max_restarts=30, time_budget_ms=500)
    goal = make_T(p=(0.0, -0.25, 0.15))
    r = ik.solve(goal, rob.q_home, "position", is_valid=lambda q: q[0] <= 0.0)
    assert r.success and r.q[0] <= 0.0


def test_closest_equivalent_avoids_full_turns():
    rob = RobotArm.from_config("ur5", config.ROBOTS["ur5"])     # articulații de ±360°
    q = np.radians([350.0, -90, 90, -90, -90, 0])
    q2 = rob.closest_equivalent(q, np.radians([-5.0, -90, 90, -90, -90, 0]))
    assert np.isclose(np.degrees(q2[0]), -10.0)
    assert np.allclose(rob.fk(q), rob.fk(q2), atol=1e-9)


def test_rate_limit():
    assert np.allclose(rate_limit([0.0, 0.0], [1.0, -0.5], 0.1), [0.1, -0.1])
    assert np.allclose(rate_limit([0.0, 0.0], [0.05, 0.02], 0.1), [0.05, 0.02])
    assert np.allclose(rate_limit([0.0, 0.0], [1.0, 1.0], [0.1, 0.02]), [0.1, 0.02])   # pe articulație


def test_below_table():
    rob = RobotArm.from_config("desktop6", config.ROBOTS["desktop6"])
    assert not rob.below_table(rob.q_home)
    q = rob.q_home.copy()
    q[1] = np.radians(100)       # umărul aplecat mult în față: gripperul intră în masă
    assert rob.below_table(q)


def test_general_axis_matches_axis_aligned():
    """O axă oblică (formula lui Rodrigues) dă aceeași rotație ca cea calculată direct."""
    a = np.array([1.0, 2.0, -2.0]) / 3.0
    arm = RobotArm("oblic", [UrdfJoint("j", make_T(p=(0, 0, 0.1)), tuple(a))], "urdf",
                   T_tool=make_T(p=(0.2, 0.0, 0.0)))
    for q in (-2.0, 0.3, 1.7):
        assert np.allclose(arm.fk([q])[:3, :3], R_from_rotvec(a * q), atol=1e-12)
    assert np.abs(arm.jacobian([0.4]) - numeric_jacobian(arm, np.array([0.4]))).max() < 1e-6


def test_urdf_loader_and_arctos_preset():
    """Loader-ul URDF (cu articulații fixe contopite) și presetul Arctos din config."""
    urdf = """<robot name="mini">
      <link name="base"/><link name="l1"/><link name="l2"/><link name="tool"/>
      <joint name="j1" type="revolute"><parent link="base"/><child link="l1"/>
        <origin xyz="0 0 0.1" rpy="0 0 0"/><axis xyz="0 0 1"/><limit lower="-1" upper="1"/></joint>
      <joint name="j2" type="continuous"><parent link="l1"/><child link="l2"/>
        <origin xyz="0 0.05 0.2" rpy="0 0 1.5707963"/><axis xyz="1 0 0"/></joint>
      <joint name="fix" type="fixed"><parent link="l2"/><child link="tool"/>
        <origin xyz="0 -0.1 0"/></joint>
    </robot>"""
    joints, T_end = load_urdf_chain(urdf, "tool")
    assert [j.name for j in joints] == ["j1", "j2"] and joints[0].q_max == 1.0
    assert np.allclose(T_end[:3, 3], [0, -0.1, 0])
    arm = RobotArm("mini", joints, "urdf", T_tool=T_end)
    assert np.allclose(arm.fk([0.0, 0.0])[:3, 3], [0.1, 0.05, 0.3], atol=1e-6)   # yaw 90°: -y devine +x
    assert np.abs(arm.jacobian([0.3, -0.7]) - numeric_jacobian(arm, np.array([0.3, -0.7]))).max() < 1e-5

    arctos = RobotArm.from_config("arctos", config.ROBOTS["arctos"])
    T = arctos.fk(arctos.q_home)        # „home” oficial: brațul în L, gripperul înainte (+x)
    assert np.allclose(T[:3, 2], [1, 0, 0], atol=1e-9) and np.allclose(T[:3, 0], [0, 0, 1], atol=1e-9)
    assert np.allclose(T[:3, 3], [0.3838, 0.0002, 0.5703], atol=1e-4)
    assert not arctos.below_table(arctos.q_home)