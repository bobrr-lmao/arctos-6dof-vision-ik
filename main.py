"""
Braț robotic 6 DOF: computer vision + cinematică inversă.

La fiecare cadru video:
  1. detectorul găsește ținta în imagine (marker ArUco / obiect colorat / YOLO)
     și îi calculează poza 3D în cadrul camerei;
  2. poza trece din cadrul camerei în cadrul robotului (unde e webcam-ul față de robot);
  3. filtrul One Euro scoate tremurul, apoi se calculează poza dorită a gripperului;
  4. IK (Levenberg-Marquardt) dă unghiurile articulațiilor;
  5. comanda e limitată ca viteză și verificată să nu intre în masă;
  6. se desenează imaginea camerei + brațul 3D; opțional, unghiurile pleacă spre brațul real.

Exemple:
  python main.py                       webcam 0, marker ArUco
  python main.py --demo                fără webcam (cameră sintetică)
  python main.py --detector color      urmărește o minge colorată
  python main.py --grbl COM3           brațul Arctos real (Arduino Mega + GRBL)
  python main.py --serial COM3         servo-uri (vezi micropython_servo.py)
  python main.py --help                toate opțiunile
"""
from __future__ import annotations

import argparse
import collections
import csv
import importlib.util
import time

import cv2
import numpy as np

import config
from kinematics import IKSolver, RobotArm, rate_limit
from robot_driver import GrblDriver, NullDriver, PrintDriver, SerialDriver
from transforms import inv_T, look_at, make_T, rot_z
from vision import (ArucoDetector, CameraIntrinsics, ColorDetector, PoseFilter,
                    SyntheticCamera, YoloDetector, draw_text, open_camera)
from visualizer import BAD, DIM, OK, TEXT, WARN, ArmView, ViewState

WINDOW = "Brat robotic - computer vision + IK"
PANEL_W, PANEL_H = 640, 480
HELP_H = 26
MODES = ("pose", "down", "position")
MODE_LABEL = {"pose": "POZA 6D (pozitie + orientare)", "down": "GRIPPER IN JOS",
              "position": "DOAR POZITIE"}
DETECTOR_LABEL = {"aruco": "marker ArUco", "color": "obiect colorat", "yolo": "YOLO"}


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Computer vision + cinematica inversa pentru un brat robotic.")
    p.add_argument("--camera", type=int, default=0, help="indexul webcam-ului (implicit 0)")
    p.add_argument("--width", type=int, default=640)
    p.add_argument("--height", type=int, default=480)
    p.add_argument("--demo", action="store_true", help="camera sintetica, fara webcam")
    p.add_argument("--robot", default=config.DEFAULT_ROBOT, choices=sorted(config.ROBOTS))
    p.add_argument("--detector", default="aruco", choices=["aruco", "color", "yolo"])
    p.add_argument("--mode", choices=MODES, default=None,
                   help="pose = pozitie+orientare, down = gripper in jos, position = doar pozitie")
    p.add_argument("--marker-size", type=float, default=config.VISION["marker_size"],
                   help="latura patratului negru al markerului, in metri")
    p.add_argument("--target-id", type=int, default=-1,
                   help="ID-ul markerului tinta (-1 = orice marker in afara celui de baza)")
    p.add_argument("--base-marker-id", type=int, default=None,
                   help="ID-ul unui marker pus pe masa la baza robotului; da pozitia camerei automat")
    p.add_argument("--calib", default=config.VISION["calibration_file"], help="fisierul de calibrare")
    p.add_argument("--hfov", type=float, default=config.VISION["default_hfov_deg"],
                   help="campul vizual orizontal estimat (grade), daca nu exista calibrare")
    p.add_argument("--grbl", default=None, metavar="PORT",
                   help="brat cu motoare pas cu pas si GRBL, ex. Arctos (COM3, /dev/ttyUSB0)")
    p.add_argument("--grbl-zero", action="store_true",
                   help="la conectare, pozitia actuala a bratului devine zero (bratul trebuie sa fie in home!)")
    p.add_argument("--serial", default=None, metavar="PORT", help="brat cu servo-uri (protocolul J,...)")
    p.add_argument("--baud", type=int, default=115200)
    p.add_argument("--print-angles", action="store_true", help="afiseaza unghiurile in consola")
    p.add_argument("--headless", action="store_true", help="fara fereastra (pentru teste)")
    p.add_argument("--frames", type=int, default=0, help="opreste dupa N cadre (0 = niciodata)")
    p.add_argument("--save-video", default=None, help="salveaza tot ce se afiseaza intr-un .mp4")
    p.add_argument("--save-last", default=None, help="salveaza ultimul cadru afisat ca imagine")
    p.add_argument("--log-csv", default=None, help="salveaza tinta si unghiurile fiecarui cadru intr-un .csv")
    return p.parse_args(argv)


def compute_goal(T_world_obj, has_orientation: bool, mode: str, tcfg: dict):
    """Poza dorită a vârfului sculei pentru ținta detectată. Întoarce (T_goal, mod_IK)."""
    p = T_world_obj[:3, 3].copy()
    standoff = tcfg["standoff"]
    if has_orientation and mode in ("pose", "position"):
        normal = T_world_obj[:3, 2]          # normala markerului, spre cameră
        p += standoff * normal               # gripperul se oprește în fața markerului
    else:
        p[2] += standoff                     # sau deasupra obiectului
    if mode == "pose" and has_orientation:
        R, ik_mode = T_world_obj[:3, :3] @ config.R_TOOL_IN_MARKER, "pose"
    elif mode in ("pose", "down"):
        R, ik_mode = config.R_TOOL_DOWN, "axis"
    else:
        R, ik_mode = np.eye(3), "position"
    p[2] = max(p[2], tcfg["table_z"] + tcfg["min_height"])   # niciodată în masă
    return make_T(R, p), ik_mode


def fit_panel(img, w, h):
    """Redimensionează păstrând proporțiile (cu benzi negre). Întoarce (panou, scară, ox, oy)."""
    ih, iw = img.shape[:2]
    s = min(w / iw, h / ih)
    nw, nh = int(round(iw * s)), int(round(ih * s))
    interp = cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR
    out = np.zeros((h, w, 3), dtype=np.uint8)
    ox, oy = (w - nw) // 2, (h - nh) // 2
    out[oy:oy + nh, ox:ox + nw] = cv2.resize(img, (nw, nh), interpolation=interp)
    return out, s, ox, oy


class App:
    def __init__(self, args):
        self.args = args
        self.rcfg = config.ROBOTS[args.robot]
        self.tcfg = dict(config.TRACKING)
        self.tcfg.update(self.rcfg.get("tracking", {}))      # reglaje specifice brațului
        self.robot = RobotArm.from_config(args.robot, self.rcfg)
        ikc = config.IK
        self.ik = IKSolver(self.robot, pos_tol=ikc["pos_tol"], rot_tol=np.radians(ikc["rot_tol_deg"]),
                           max_iters=ikc["max_iters"], rot_weight=ikc["rot_weight"],
                           max_restarts=ikc["max_restarts"], time_budget_ms=ikc["time_budget_ms"])
        self.mode = args.mode or self.tcfg["default_mode"]
        self.marker_size = args.marker_size

        # --- camera
        if args.demo:
            self.cap = SyntheticCamera(args.width, args.height, args.hfov,
                                       target="ball" if args.detector == "color" else "aruco",
                                       marker_size=self.marker_size,
                                       dictionary=config.VISION["aruco_dictionary"],
                                       ball_diameter=config.VISION["ball_diameter"],
                                       speed=self.rcfg.get("demo_speed", 1.0))
            self.intr = self.cap.intr
        else:
            self.cap = open_camera(args.camera, args.width, args.height)
            w = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or args.width
            h = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or args.height
            self.intr = CameraIntrinsics.load_or_estimate(args.calib, w, h, args.hfov)

        # --- unde e camera față de robot (din config sau din markerul de bază)
        self.T_world_cam = look_at(self.rcfg["camera_eye"], self.rcfg["camera_look_at"])
        self.scale = float(self.rcfg.get("workspace_scale", 1.0))
        self.base_id = args.base_marker_id
        self.base_seen = False
        self.base_detector = None
        if self.base_id is not None:
            bm = config.BASE_MARKER
            self.T_world_basemarker = make_T(rot_z(np.radians(bm["yaw_deg"])), bm["position"])
            self.base_filter = PoseFilter(0.3, 0.2, 1.0, reset_after=1e9)
            self.marker_sizes = {self.base_id: bm["size"]}
            self.scale = 1.0     # cu markerul de bază lucrăm în metri reali
            if self.base_id == args.target_id:
                raise RuntimeError("--target-id si --base-marker-id trebuie sa fie diferite")
            if args.demo:
                # În demo punem markerul de bază pe masa virtuală, văzut din poziția camerei.
                self.cap.add_static_marker(self.base_id, inv_T(self.T_world_cam) @ self.T_world_basemarker,
                                           bm["size"])
        else:
            self.marker_sizes = {}
        if args.demo:
            # În demo, mingea (detectorul de culoare) se rostogolește pe masă, în raza brațului.
            self.cap.set_table_path(self.T_world_cam, self.rcfg.get("demo_table_center", (0.2, 0.0)),
                                    self.scale, self.tcfg["table_z"])
            if args.detector == "yolo":
                print("Atentie: scena sintetica nu contine obiecte pentru YOLO. "
                      "Detectorul YOLO are sens cu webcam-ul (fara --demo).")

        self.detector_kind = args.detector
        self.detector = self._make_detector(args.detector)
        self.yolo_available = importlib.util.find_spec("ultralytics") is not None
        self.filter = PoseFilter(self.tcfg["filter_min_cutoff"], self.tcfg["filter_beta"],
                                 self.tcfg["filter_rot_cutoff"], reset_after=self.tcfg["lost_timeout"])
        self.view = ArmView(self.robot, PANEL_W, PANEL_H, center=self.rcfg["view_center"],
                            distance=self.rcfg["view_distance"])

        if args.grbl:
            self.driver = GrblDriver(args.grbl, config.GRBL, self.robot.n, args.baud, set_zero=args.grbl_zero)
            print(f"[GRBL] conectat pe {args.grbl}. Motoarele sunt OPRITE: apasa [e] in fereastra "
                  "ca bratul real sa urmareasca simularea.", flush=True)
        elif args.serial:
            self.driver = SerialDriver(args.serial, config.SERVO, self.robot.n, args.baud)
        elif args.print_angles:
            self.driver = PrintDriver(self.robot.joint_names)
        else:
            self.driver = NullDriver()

        # --- starea urmăririi
        self.q_cmd = self.robot.q_home.copy()     # comanda trimisă brațului
        self.q_ik = self.q_cmd.copy()             # ultima soluție IK acceptată
        self.paused = False
        self.detections = []
        self.target_world = None
        self.target_has_orientation = False
        self.target_id_used = None
        self.last_seen = -1e9
        self.goal = None
        self.goal_mode = None
        self.ik_result = None
        self.collision = False
        self.last_frame = None
        self.panel_map = (1.0, 0, 0)
        self.message = ("", 0.0)
        self.fps = 0.0
        self.stats = collections.Counter()
        self.ik_times = collections.deque(maxlen=300)
        self._window_seen = False
        self._last_canvas = None
        self.via_home = False                     # retragere prin „home” când drumul direct lovește masa
        self.need_explore = True                  # la prima țintă căutăm o configurație comodă
        self.csv = None
        if args.log_csv:
            self.csv = open(args.log_csv, "w", newline="", encoding="utf-8")
            self.csv_writer = csv.writer(self.csv)
            self.csv_writer.writerow(
                ["t_s", "tinta_vazuta", "tinta_x_m", "tinta_y_m", "tinta_z_m", "ik_ok",
                 "eroare_pozitie_mm", "eroare_orientare_grd", "timp_ik_ms"]
                + [f"q{i + 1}_{n}_grd" for i, n in enumerate(self.robot.joint_names)])

    # ------------------------------------------------------------------ setup
    def _make_detector(self, kind):
        v = config.VISION
        if kind == "aruco":
            return ArucoDetector(self.intr, self.marker_size, v["aruco_dictionary"], self.marker_sizes)
        if kind == "color":
            return ColorDetector(self.intr, v["ball_diameter"], v["hsv_low"], v["hsv_high"])
        return YoloDetector(self.intr, v["yolo_model"], v["yolo_classes"], v["yolo_confidence"])

    def flash(self, text, seconds=2.5):
        self.message = (text, time.monotonic() + seconds)
        print(text, flush=True)

    # --------------------------------------------------------------- un cadru
    def step(self, frame, t, dt):
        self.last_frame = frame
        self.collision = False
        dets = self.detector.detect(frame)
        self.detections = dets

        # 1) Markerul de bază (dacă există) dă direct poza camerei față de robot:
        #    T_lume_camera = T_lume_marker · (T_camera_marker)⁻¹
        if self.base_id is not None:
            if self.detector_kind == "aruco":
                base_dets = dets
            else:
                if self.base_detector is None:
                    self.base_detector = ArucoDetector(self.intr, self.marker_size,
                                                       config.VISION["aruco_dictionary"], self.marker_sizes)
                base_dets = self.base_detector.detect(frame)
            base = next((d for d in base_dets if d.marker_id == self.base_id), None)
            if base is not None:
                T_wc = self.T_world_basemarker @ inv_T(base.T_cam_obj)
                self.T_world_cam = self.base_filter.update(T_wc, t)
                self.base_seen = True

        # 2) Ținta: din cadrul camerei în cadrul robotului, apoi filtrată.
        target = self._pick_target(dets)
        if target is not None:
            if (t - self.last_seen) > self.tcfg["lost_timeout"]:
                self.need_explore = True     # ținta abia a apărut: alegem o configurație comodă
            T_cam_obj = target.T_cam_obj.copy()
            T_cam_obj[:3, 3] *= self.scale
            self.target_world = self.filter.update(self.T_world_cam @ T_cam_obj, t)
            self.target_has_orientation = target.has_orientation
            self.target_id_used = target.marker_id
            self.last_seen = t
            self.stats["cadre_cu_tinta"] += 1
        lost = (t - self.last_seen) > self.tcfg["lost_timeout"]

        # 3) Cinematica inversă (pornind de la soluția anterioară -> mișcare continuă).
        res = None
        if not self.paused and self.target_world is not None and not lost:
            self.goal, self.goal_mode = compute_goal(self.target_world, self.target_has_orientation,
                                                     self.mode, self.tcfg)
            res = self.ik.solve(self.goal, self.q_ik, self.goal_mode,
                                is_valid=self._clear_of_table, explore=self.need_explore)
            self.need_explore = False
            self.ik_result = res
            self.ik_times.append(res.time_ms)
            self.stats["ik_apeluri"] += 1
            self.stats["ik_ok"] += int(res.success)
            self.collision = not self._clear_of_table(res.q)
            if not self.collision:
                self.q_ik = res.q
            else:
                self.stats["respinse_coliziune"] += 1

        # 4) Comanda: viteză limitată și fără coliziuni cu masa. Dacă drumul direct
        #    (linie dreaptă în spațiul articulațiilor) ar trece prin masă, brațul se
        #    retrage întâi în poziția „home” și abia apoi pleacă spre noua soluție.
        table = self.tcfg["table_z"]
        max_delta = np.radians(self.tcfg["max_joint_speed_deg"]) * dt
        q_next = rate_limit(self.q_cmd, self.robot.q_home if self.via_home else self.q_ik, max_delta)
        if self.robot.below_table(q_next, table) and not self.via_home:
            self.via_home = True
            q_next = rate_limit(self.q_cmd, self.robot.q_home, max_delta)
        if self.robot.below_table(q_next, table):
            self.collision = True          # blocat: rămânem pe loc
        else:
            self.q_cmd = q_next
        if self.via_home and np.max(np.abs(self.q_cmd - self.robot.q_home)) < np.radians(1.0):
            self.via_home = False
        self.driver.send(self.q_cmd)
        if self.csv is not None:
            self._log_row(t, target is not None, res)

    def _clear_of_table(self, q) -> bool:
        return not self.robot.below_table(q, self.tcfg["table_z"])

    def _log_row(self, t, seen, res):
        p = self.target_world[:3, 3] if self.target_world is not None else (np.nan,) * 3
        row = [f"{t:.3f}", int(seen)] + [f"{v:.4f}" for v in p]
        if res is not None:
            row += [int(res.success), f"{res.pos_error * 1000:.2f}",
                    f"{np.degrees(res.rot_error):.2f}", f"{res.time_ms:.2f}"]
        else:
            row += ["", "", "", ""]
        row += [f"{d:.2f}" for d in np.degrees(self.q_cmd)]
        self.csv_writer.writerow(row)

    def _pick_target(self, dets):
        cands = [d for d in dets if self.base_id is None or d.marker_id != self.base_id]
        if self.args.target_id >= 0 and self.detector_kind == "aruco":
            cands = [d for d in cands if d.marker_id == self.args.target_id]
        if not cands:
            return None
        same = [d for d in cands if d.marker_id is not None and d.marker_id == self.target_id_used]
        return same[0] if same else cands[0]   # nu sărim între markere dacă se văd mai multe

    # --------------------------------------------------------------- desen
    def compose(self, frame, t):
        cam = frame.copy()
        highlight = {self.target_id_used} if (t - self.last_seen) < 0.2 else set()
        self.detector.draw(cam, self.detections, highlight)
        panel, s, ox, oy = fit_panel(cam, PANEL_W, PANEL_H)
        self.panel_map = (s, ox, oy)
        self._draw_camera_hud(panel, t)
        viz = self.view.render(ViewState(
            q=self.q_cmd,
            target_T=self.target_world if (t - self.last_seen) <= self.tcfg["lost_timeout"] else None,
            target_has_orientation=self.target_has_orientation,
            target_size=self.marker_size * self.scale,
            goal_T=self.goal if not self.paused else None,
            goal_mode=self.goal_mode or "",
            ik_ok=None if self.ik_result is None else bool(self.ik_result.success and not self.collision),
            collision=self.collision,
            T_world_cam=self.T_world_cam,
            cam_fov=(self.intr.width / (2 * self.intr.fx), self.intr.height / (2 * self.intr.K[1, 1])),
            base_marker_T=self.T_world_basemarker if self.base_id is not None else None,
            base_marker_size=config.BASE_MARKER["size"],
            hud=self._robot_hud(t)))
        canvas = np.vstack([np.hstack([panel, viz]), self._help_bar()])
        return canvas

    def _draw_camera_hud(self, panel, t):
        src = "camera sintetica (demo)" if self.args.demo else f"webcam {self.args.camera}"
        cal = "calibrata" if self.intr.calibrated else "necalibrata - FOV estimat"
        lines = [(f"{src}  {self.intr.width}x{self.intr.height}  ({cal})",
                  TEXT if self.intr.calibrated or self.args.demo else WARN)]
        det = f"Detector [m]: {DETECTOR_LABEL[self.detector_kind]}"
        if self.detector_kind == "aruco":
            det += f"  latura {self.marker_size * 100:.1f} cm"
        lines.append((det, TEXT))
        if self.base_id is not None:
            lines.append((f"Marker baza id {self.base_id}: " + ("gasit" if self.base_seen else "negasit (folosesc config)"),
                          OK if self.base_seen else WARN))
        if self.target_world is not None and (t - self.last_seen) <= self.tcfg["lost_timeout"]:
            x, y, z = self.target_world[:3, 3] * 100
            lines.append((f"Tinta (cadrul robotului): x={x:+.1f} y={y:+.1f} z={z:+.1f} cm", OK))
        elif self.detector_kind == "aruco":
            lines.append(("Arata un marker ArUco camerei (25-50 cm)", WARN))
        else:
            lines.append(("Tinta negasita", WARN))
        if self.detector_kind == "color":
            lines.append(("Click pe obiect ca sa-i alegi culoarea", DIM))
        y = 20
        for text, color in lines:
            draw_text(panel, text, (10, y), color, 0.48)
            y += 19
        if self.detector_kind == "color" and getattr(self.detector, "mask", None) is not None:
            thumb = cv2.cvtColor(cv2.resize(self.detector.mask, (128, 96)), cv2.COLOR_GRAY2BGR)
            panel[PANEL_H - 104:PANEL_H - 8, PANEL_W - 136:PANEL_W - 8] = thumb
            cv2.rectangle(panel, (PANEL_W - 137, PANEL_H - 105), (PANEL_W - 7, PANEL_H - 7), DIM, 1)
        msg, until = self.message
        if msg and time.monotonic() < until:
            draw_text(panel, msg, (10, PANEL_H - 14), WARN, 0.5)

    def _robot_hud(self, t):
        hud = [(f"Brat: {self.robot.name} ({self.robot.n} DOF)   comanda: {self.driver.name}", TEXT)]
        mode = f"Mod IK [o]: {MODE_LABEL[self.mode]}"
        if self.mode == "pose" and self.goal_mode == "axis":
            mode += " -> in jos (tinta fara orientare)"
        hud.append((mode, TEXT))
        lost = (t - self.last_seen) > self.tcfg["lost_timeout"]
        r = self.ik_result
        if self.paused:
            hud.append(("PAUZA - [spatiu] pentru a relua", WARN))
        elif self.target_world is None or lost:
            hud.append(("Astept tinta... bratul sta pe loc", DIM))
        elif r is not None:
            err = f"{r.pos_error * 1000:.1f} mm / {np.degrees(r.rot_error):.1f} grd"
            if r.success:
                hud.append((f"IK: OK  eroare {err}  it {r.iterations}  {r.time_ms:.1f} ms", OK))
            else:
                color = BAD if (not r.reachable or self.collision) else WARN
                hud.append((f"IK aproximativ: {r.note}", color))
                hud.append((f"   eroare ramasa {err}", color))
        if self.collision:
            hud.append(("Solutia ar lovi masa: bratul ramane pe loc", BAD))
        elif self.via_home:
            hud.append(("Drumul direct atinge masa: trec prin pozitia home", WARN))
        colors = {"ok": OK, "warn": WARN, "bad": BAD, "dim": DIM}
        for text, level in self.driver.status_lines():
            hud.append((text, colors.get(level, TEXT)))
        clamped = getattr(self.driver, "clamped", None)
        if clamped is not None and np.any(clamped):
            hud.append(("Servo la limita: " + ", ".join(f"J{i + 1}" for i in np.flatnonzero(clamped)), WARN))
        avg = np.mean(self.ik_times) if self.ik_times else 0.0
        hud.append((f"FPS {self.fps:4.1f}   IK mediu {avg:.2f} ms", DIM))
        return hud

    def _help_bar(self):
        bar = np.full((HELP_H, 2 * PANEL_W, 3), (24, 22, 20), dtype=np.uint8)
        robot = "e motoare | g gripper | " if hasattr(self.driver, "enable") else ""
        draw_text(bar, "q iesire | o mod IK | spatiu pauza | h home | m detector | p captura | " + robot +
                       "3D: mouse, rotita, a/d/w/s, r",
                  (10, 18), DIM, 0.45)
        return bar

    # ------------------------------------------------------------ interacțiune
    def on_mouse(self, event, x, y, flags, param=None):
        if x >= PANEL_W or event == cv2.EVENT_LBUTTONUP:
            self.view.on_mouse(event, x - PANEL_W, y, flags)
        elif (event == cv2.EVENT_LBUTTONDOWN and self.detector_kind == "color"
              and self.last_frame is not None and y < PANEL_H):
            s, ox, oy = self.panel_map
            fx, fy = int((x - ox) / s), int((y - oy) / s)
            h, w = self.last_frame.shape[:2]
            if 0 <= fx < w and 0 <= fy < h:
                self.flash(self.detector.set_color_from_pixel(self.last_frame, fx, fy))

    def handle_key(self, key) -> bool:
        """Întoarce False când trebuie să ieșim."""
        if key == 255 or key < 0:
            return True
        if key in (27, ord("q")):
            return False
        if key == ord("o"):
            self.mode = MODES[(MODES.index(self.mode) + 1) % len(MODES)]
            self.flash(f"Mod IK: {MODE_LABEL[self.mode]}")
        elif key == ord(" "):
            self.paused = not self.paused
            self.flash("Pauza" if self.paused else "Urmarire reluata")
        elif key == ord("h"):
            self.q_ik = self.robot.q_home.copy()
            self.need_explore = True
            self.paused = True
            self.flash("Home - apasa spatiu ca sa reiei urmarirea")
        elif key == ord("m"):
            self._next_detector()
        elif key == ord("e") and hasattr(self.driver, "enable"):
            self._toggle_motors()
        elif key == ord("g") and hasattr(self.driver, "gripper"):
            self.flash(self.driver.gripper(not self.driver.gripper_open))
        elif key == ord("u") and hasattr(self.driver, "unlock"):
            self.flash(self.driver.unlock())
        elif key == ord("p"):
            name = time.strftime("captura_%Y%m%d_%H%M%S.png")
            if self._last_canvas is not None:
                cv2.imwrite(name, self._last_canvas)
                self.flash(f"Salvat {name}")
        else:
            self.view.handle_key(key)
        return True

    def _toggle_motors(self):
        """Pornește/oprește trimiterea comenzilor către brațul real."""
        if self.driver.enabled:
            self.driver.disable()
            self.flash("Motoare OPRITE")
            return
        ok, msg, q_real = self.driver.enable()
        if ok and q_real is not None:
            # Simularea pornește din poziția reală a brațului, ca să nu existe un salt:
            # de aici încolo limitatorul de viteză duce brațul lin spre ținta IK.
            q_real = np.asarray(q_real, dtype=float)
            if np.any(q_real < self.robot.lower - 1e-6) or np.any(q_real > self.robot.upper + 1e-6):
                self.driver.disable()
                ok, msg = False, ("Pozitia raportata de GRBL e in afara limitelor articulatiilor. "
                                  "Verifica zero-ul (home) si config.GRBL")
            else:
                self.q_cmd = q_real.copy()
                self.via_home = False
        self.flash(msg)

    def _next_detector(self):
        kinds = ["aruco", "color"] + (["yolo"] if self.yolo_available else [])
        kind = kinds[(kinds.index(self.detector_kind) + 1) % len(kinds)]
        try:
            self.detector = self._make_detector(kind)
        except RuntimeError as exc:
            self.flash(str(exc))
            return
        self.detector_kind = kind
        self.filter.reset()
        self.target_id_used = None
        if isinstance(self.cap, SyntheticCamera):
            self.cap.set_target("ball" if kind == "color" else "aruco")
        self.flash(f"Detector: {DETECTOR_LABEL[kind]}")

    # -------------------------------------------------------------- bucla
    def run(self):
        a = self.args
        if not a.headless:
            # GUI_NORMAL: fără bara de unelte Qt, ca mouse-ul să ajungă la vizualizarea 3D
            cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE | getattr(cv2, "WINDOW_GUI_NORMAL", 0))
            cv2.setMouseCallback(WINDOW, self.on_mouse)
        writer = None
        t_prev, wall_prev, frames, failures = None, time.perf_counter(), 0, 0
        print(f"Pornit: brat '{self.robot.name}', detector {DETECTOR_LABEL[self.detector_kind]}, "
              f"mod {MODE_LABEL[self.mode]}. Apasa q pentru iesire.", flush=True)
        try:
            while True:
                ok, frame = self.cap.read()
                if not ok or frame is None:
                    failures += 1
                    if failures > 30:
                        print("Camera nu mai trimite imagini. Ies.")
                        break
                    continue
                failures = 0
                t = self.cap.time if isinstance(self.cap, SyntheticCamera) else time.perf_counter()
                dt = float(np.clip((t - t_prev) if t_prev is not None else 1 / 30, 1e-3, 0.1))
                t_prev = t
                self.step(frame, t, dt)
                frames += 1
                canvas = self.compose(frame, t)
                self._last_canvas = canvas
                now = time.perf_counter()
                inst = 1.0 / max(now - wall_prev, 1e-6)
                self.fps = inst if self.fps == 0 else 0.9 * self.fps + 0.1 * inst
                wall_prev = now

                if a.save_video:
                    if writer is None:
                        h, w = canvas.shape[:2]
                        writer = cv2.VideoWriter(a.save_video, cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (w, h))
                    writer.write(canvas)
                if not a.headless:
                    cv2.imshow(WINDOW, canvas)
                    key = cv2.waitKey(1) & 0xFF
                    if not self.handle_key(key):
                        break
                    visible = cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE)
                    if visible >= 1:
                        self._window_seen = True
                    elif self._window_seen:
                        break           # fereastra a fost închisă din X
                if a.frames and frames >= a.frames:
                    break
        except KeyboardInterrupt:
            pass
        finally:
            if a.save_last and self._last_canvas is not None:
                cv2.imwrite(a.save_last, self._last_canvas)
            if writer is not None:
                writer.release()
            if self.csv is not None:
                self.csv.close()
                print(f"Unghiurile au fost salvate in {a.log_csv}")
            self.cap.release()
            self.driver.close()
            if not a.headless:
                cv2.destroyAllWindows()
            self._print_summary(frames)

    def _print_summary(self, frames):
        st = self.stats
        calls = st["ik_apeluri"]
        print(f"Cadre: {frames}, cu tinta: {st['cadre_cu_tinta']}, IK reusit: {st['ik_ok']}/{calls}"
              + (f" ({100.0 * st['ik_ok'] / calls:.1f}%)" if calls else "")
              + (f", timp IK mediu {np.mean(self.ik_times):.2f} ms" if self.ik_times else "")
              + (f", solutii respinse (masa): {st['respinse_coliziune']}" if st["respinse_coliziune"] else ""))
        print("Unghiuri finale [grade]: " + ", ".join(f"{d:+.1f}" for d in np.degrees(self.q_cmd)))


def main(argv=None):
    args = parse_args(argv)
    try:
        app = App(args)
    except RuntimeError as exc:
        print(f"Eroare: {exc}")
        return 1
    app.run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
