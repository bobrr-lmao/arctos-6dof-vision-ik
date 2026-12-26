"""Teste pentru computer vision: markere ArUco, obiect colorat, YOLO (simulat),
filtre, calibrarea camerei și generarea markerelor de tipărit."""
import glob
import json
import os
import sys
import tempfile
import types

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import calibrate_camera  # noqa: E402
import config  # noqa: E402
import generate_markers  # noqa: E402
from transforms import make_T, rot_x, rot_y, rotation_angle  # noqa: E402
from vision import (ArucoDetector, CameraIntrinsics, ColorDetector, OneEuroFilter,  # noqa: E402
                    PoseFilter, SyntheticCamera, render_plane)


def test_aruco_pose_accuracy():
    cam = SyntheticCamera(marker_size=0.06, seed=1)
    det = ArucoDetector(cam.intr, 0.06)
    pos, rot = [], []
    for i in range(240):
        ok, img = cam.read()
        d = det.detect(img)
        assert len(d) == 1 and d[0].marker_id == 1
        T = d[0].T_cam_obj
        pos.append(np.linalg.norm(T[:3, 3] - cam.last_pose[:3, 3]))
        rot.append(np.degrees(rotation_angle(T[:3, :3], cam.last_pose[:3, :3])))
    assert np.percentile(pos, 95) < 0.010, f"eroare pozitie p95 = {np.percentile(pos, 95) * 1000:.1f} mm"
    assert np.percentile(rot, 95) < 4.0, f"eroare orientare p95 = {np.percentile(rot, 95):.1f} grade"


def test_aruco_marker_sizes_per_id():
    """Un marker de altă mărime (cel de bază) trebuie să dea tot distanța corectă."""
    cam = SyntheticCamera(marker_size=0.06, seed=2)
    T_true = make_T(rot_x(np.pi), (0.03, -0.02, 0.5))
    cam.add_static_marker(0, T_true, 0.10)
    cam.set_target("none")
    ok, img = cam.read()
    det = ArucoDetector(cam.intr, 0.06, sizes={0: 0.10})
    d = [x for x in det.detect(img) if x.marker_id == 0]
    assert len(d) == 1
    assert np.linalg.norm(d[0].T_cam_obj[:3, 3] - T_true[:3, 3]) < 0.005


def test_color_detector_distance():
    cam = SyntheticCamera(target="ball", seed=3)
    det = ColorDetector(cam.intr, 0.067)
    errs = []
    for _ in range(120):
        ok, img = cam.read()
        d = det.detect(img)
        assert len(d) == 1 and not d[0].has_orientation
        p_true = cam.last_pose[:3, 3]
        errs.append(np.linalg.norm(d[0].T_cam_obj[:3, 3] - p_true) / np.linalg.norm(p_true))
    assert max(errs) < 0.03


def test_color_from_click():
    cam = SyntheticCamera(target="ball", ball_color_bgr=(200, 80, 40), seed=4)   # minge albastră
    det = ColorDetector(cam.intr, 0.067)
    ok, img = cam.read()
    assert det.detect(img) == []                     # culoarea implicită e galben-verde
    u, v, w = cam.intr.K @ cam.last_pose[:3, 3]
    det.set_color_from_pixel(img, int(u / w), int(v / w))
    assert len(det.detect(img)) == 1


def test_intrinsics_save_load_and_scale():
    intr = CameraIntrinsics.from_fov(640, 480, 65.0)
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "calib.json")
        intr.save(path, rms=0.3)
        loaded = CameraIntrinsics.load(path)
        assert np.allclose(loaded.K, intr.K) and loaded.calibrated
        big = CameraIntrinsics.load(path, 1280, 960)
        assert np.isclose(big.fx, 2 * intr.fx) and np.isclose(big.K[0, 2], 640.0)


def test_pixel_ray():
    intr = CameraIntrinsics.from_fov(640, 480, 65.0)
    assert np.allclose(intr.pixel_ray(320, 240), [0, 0, 1])
    p = np.array([0.1, -0.05, 0.6])
    u, v, w = intr.K @ p
    assert np.allclose(intr.pixel_ray(u / w, v / w), p / np.linalg.norm(p))


def test_one_euro_filter():
    rng = np.random.default_rng(5)
    f = OneEuroFilter(config.TRACKING["filter_min_cutoff"], config.TRACKING["filter_beta"])
    out = [f(np.array([1.0]) + rng.normal(0, 0.01, 1), i / 30) for i in range(300)]
    assert np.std(out[50:]) < 0.5 * 0.01                 # zgomotul scade la mai puțin de jumătate
    f.reset()
    out = [f(np.array([i / 30.0]), i / 30) for i in range(300)]   # rampă: 1 m/s
    assert abs(out[-1][0] - 299 / 30.0) < 0.05           # întârziere < 50 ms la 1 m/s


def test_pose_filter_resets_after_gap():
    pf = PoseFilter(reset_after=0.5)
    pf.update(make_T(p=(0, 0, 0)), 0.0)
    T = pf.update(make_T(rot_y(1.0), (1, 0, 0)), 2.0)   # ținta revine după 2 s în alt loc
    assert np.allclose(T[:3, 3], [1, 0, 0]) and rotation_angle(T[:3, :3], rot_y(1.0)) < 1e-9


def test_camera_calibration_on_synthetic_images():
    K = np.array([[610.0, 0, 322.0], [0, 610.0, 238.0], [0, 0, 1]])
    sq = 40
    board = np.kron((np.indices((7, 10)).sum(axis=0) % 2), np.ones((sq, sq)))
    board = cv2.copyMakeBorder((255 * (1 - board)).astype(np.uint8), sq, sq, sq, sq,
                               cv2.BORDER_CONSTANT, value=255)
    w_m, h_m = 12 * 0.025, 9 * 0.025                    # 10x7 pătrate + margine albă
    rng = np.random.default_rng(6)
    with tempfile.TemporaryDirectory() as d:
        n = 0
        for i in range(30):
            if n == 16:
                break
            R = rot_x(np.pi + rng.uniform(-0.5, 0.5)) @ rot_y(rng.uniform(-0.5, 0.5))
            p = (rng.uniform(-0.08, 0.08), rng.uniform(-0.06, 0.06), rng.uniform(0.45, 0.7))
            img = np.full((480, 640), 120, np.uint8)
            if not render_plane(img, K, make_T(R, p), board, w_m, h_m):
                continue
            if calibrate_camera.find_corners(img, (9, 6), accurate=True) is None:
                continue
            cv2.imwrite(os.path.join(d, f"v{n:02d}.png"), cv2.cvtColor(img, cv2.COLOR_GRAY2BGR))
            n += 1
        assert n >= 10, "prea putine imagini sintetice cu tabla vizibila"
        out = os.path.join(d, "calib.json")
        assert calibrate_camera.main(["--images", os.path.join(d, "*.png"), "--out", out]) == 0
        with open(out, encoding="utf-8") as f:
            data = json.load(f)
        K_est = np.array(data["K"])
        assert abs(K_est[0, 0] / 610.0 - 1) < 0.02 and abs(K_est[1, 1] / 610.0 - 1) < 0.02
        assert abs(K_est[0, 2] - 322) < 6 and abs(K_est[1, 2] - 238) < 6
        assert data["rms_px"] < 0.5
        # Detectorul rapid (cel folosit live) trebuie să dea aceeași formă a colțurilor,
        # iar eroarea pe fiecare imagine trebuie să fie coerentă cu eroarea RMS totală.
        imgs = [calibrate_camera.find_corners(cv2.imread(f, cv2.IMREAD_GRAYSCALE), (9, 6))
                for f in sorted(glob.glob(os.path.join(d, "*.png")))]
        imgs = [c for c in imgs if c is not None]
        assert len(imgs) >= 8 and all(c.shape == (54, 1, 2) for c in imgs)
        obj = calibrate_camera.board_points((9, 6), 0.025)
        rms, _, _, per_view = calibrate_camera.calibrate([obj] * len(imgs), imgs, (640, 480))
        assert rms < 0.5 and max(per_view) < 1.0


def test_generate_markers():
    with tempfile.TemporaryDirectory() as d:
        assert generate_markers.main(["--out", d]) == 0
        with open(os.path.join(d, "markere.pdf"), "rb") as f:
            pdf = f.read()
        assert pdf.startswith(b"%PDF-1.4") and b"/Count 3" in pdf and pdf.rstrip().endswith(b"%%EOF")
        det = ArucoDetector(CameraIntrinsics.from_fov(800, 800, 60), 0.06)
        for name, mid in (("marker_id1.png", 1), ("marker_id0_baza.png", 0)):
            ids = [x.marker_id for x in det.detect(cv2.imread(os.path.join(d, name)))]
            assert ids == [mid]
        gray = cv2.imread(os.path.join(d, "tabla_sah.png"), cv2.IMREAD_GRAYSCALE)
        assert calibrate_camera.find_corners(gray, (9, 6), accurate=True) is not None
        assert len(glob.glob(os.path.join(d, "*"))) == 4


def test_yolo_detector_with_fake_model():
    """Logica detectorului YOLO (adâncimea din lățimea cutiei), cu un model simulat."""
    class Arr:
        def __init__(self, a):
            self.a = np.asarray(a)

        def cpu(self):
            return self

        def numpy(self):
            return self.a

    class FakeYOLO:
        names = {0: "person", 39: "bottle", 41: "cup"}

        def __init__(self, model):
            pass

        def predict(self, frame, conf, classes, verbose):
            assert set(classes) == {39, 41}
            boxes = types.SimpleNamespace(xyxy=Arr([[285.0, 200.0, 355.0, 300.0]]),
                                          cls=Arr([39]), conf=Arr([0.9]))
            return [types.SimpleNamespace(boxes=boxes)]

    fake = types.ModuleType("ultralytics")
    fake.YOLO = FakeYOLO
    old = sys.modules.get("ultralytics")
    sys.modules["ultralytics"] = fake
    try:
        from vision import YoloDetector
        intr = CameraIntrinsics.from_fov(640, 480, 65.0)
        det = YoloDetector(intr, "fake.pt", {"bottle": 0.07, "cup": 0.08})
        d = det.detect(np.zeros((480, 640, 3), np.uint8))
        assert len(d) == 1 and d[0].name == "bottle"
        z = intr.fx * 0.07 / 70.0                   # sticla de 7 cm apare lată de 70 px
        assert np.allclose(d[0].T_cam_obj[:3, 3], intr.pixel_ray(320, 250) * z / intr.pixel_ray(320, 250)[2])
    finally:
        if old is None:
            sys.modules.pop("ultralytics", None)
        else:
            sys.modules["ultralytics"] = old
