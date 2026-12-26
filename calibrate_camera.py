"""
Calibrarea webcam-ului cu o tablă de șah (pagina 3 din markere.pdf).

Calibrarea află distanța focală, centrul optic și distorsiunea lentilei. Le
salvează în camera_calib.json, pe care main.py îl încarcă automat. Fără
calibrare, distanțele măsurate de cameră pot greși cu aproximativ 10%.

Folosire:
  python calibrate_camera.py                        webcam 0, captură automată
  python calibrate_camera.py --camera 1 --count 25
  python calibrate_camera.py --images "poze/*.jpg"  din poze făcute dinainte

Cum obții o calibrare bună:
  - lipește foaia pe ceva perfect plan (carton, o carte) și măsoară latura unui pătrat;
  - mișcă tabla prin tot cadrul (și în colțuri), la distanțe diferite;
  - înclin-o în toate direcțiile (cam 20-45 de grade), nu doar paralel cu camera;
  - ține tabla nemișcată o clipă: programul capturează singur doar imaginile clare.
O eroare RMS sub 0.5 px e foarte bună, sub 1 px e acceptabilă.
"""
from __future__ import annotations

import argparse
import glob
import time

import cv2
import numpy as np

import config
from vision import CameraIntrinsics, draw_text, open_camera

WINDOW = "Calibrare camera"


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Calibrarea camerei cu o tabla de sah.")
    p.add_argument("--camera", type=int, default=0)
    p.add_argument("--width", type=int, default=640)
    p.add_argument("--height", type=int, default=480)
    p.add_argument("--cols", type=int, default=9, help="colturi interioare pe orizontala (implicit 9)")
    p.add_argument("--rows", type=int, default=6, help="colturi interioare pe verticala (implicit 6)")
    p.add_argument("--square-mm", type=float, default=25.0, help="latura unui patrat, in mm")
    p.add_argument("--count", type=int, default=20, help="cate capturi pentru calibrare")
    p.add_argument("--images", default=None, help="calibreaza din imagini (ex. \"poze/*.jpg\")")
    p.add_argument("--out", default=config.VISION["calibration_file"])
    p.add_argument("--full-model", action="store_true", help="estimeaza si k3 (lentile foarte largi)")
    p.add_argument("--save-frames", default=None, help="director in care sa salvezi capturile")
    return p.parse_args(argv)


def find_corners(gray, pattern, accurate=False):
    """Colțurile interioare ale tablei, cu precizie sub-pixel, sau None."""
    if accurate and hasattr(cv2, "findChessboardCornersSB"):
        ok, corners = cv2.findChessboardCornersSB(gray, pattern, flags=cv2.CALIB_CB_EXHAUSTIVE
                                                  | cv2.CALIB_CB_ACCURACY)
        if ok:
            return corners.reshape(-1, 1, 2).astype(np.float32)
    flags = cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE
    if not accurate:
        flags |= cv2.CALIB_CB_FAST_CHECK          # renunță repede dacă nu e nicio tablă
    ok, corners = cv2.findChessboardCorners(gray, pattern, flags=flags)
    if not ok:
        return None
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 40, 0.001)
    corners = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
    return corners.reshape(-1, 1, 2).astype(np.float32)   # aceeași formă în orice versiune OpenCV


def board_points(pattern, square_m):
    cols, rows = pattern
    obj = np.zeros((cols * rows, 3), np.float32)
    obj[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * square_m
    return obj


def view_signature(corners, pattern, w, h):
    """Descrie unde e tabla și cum e înclinată, ca să capturăm doar imagini diferite."""
    cols, rows = pattern
    c = corners.reshape(rows, cols, 2)
    tl, tr, br, bl = c[0, 0], c[0, -1], c[-1, -1], c[-1, 0]
    quad = np.array([tl, tr, br, bl], dtype=np.float32)
    area = cv2.contourArea(quad)
    center = quad.mean(axis=0)
    top, bottom = np.linalg.norm(tr - tl), np.linalg.norm(br - bl)
    left, right = np.linalg.norm(bl - tl), np.linalg.norm(br - tr)
    return np.array([center[0] / w, center[1] / h, np.sqrt(area / (w * h)),
                     np.log(top / bottom) * 2.0, np.log(left / right) * 2.0])


def calibrate(obj_list, img_list, size, full_model=False):
    flags = 0 if full_model else cv2.CALIB_FIX_K3
    rms, K, dist, rvecs, tvecs = cv2.calibrateCamera(obj_list, img_list, size, None, None, flags=flags)
    per_view = []
    for obj, img, r, t in zip(obj_list, img_list, rvecs, tvecs):
        proj, _ = cv2.projectPoints(obj, r, t, K, dist)
        diff = proj.reshape(-1, 2) - np.asarray(img).reshape(-1, 2)
        per_view.append(float(np.sqrt(np.mean(np.sum(diff ** 2, axis=1)))))
    return rms, K, dist.ravel(), per_view


def report_and_save(rms, K, dist, per_view, size, out):
    w, h = size
    hfov = np.degrees(2 * np.arctan(w / (2 * K[0, 0])))
    vfov = np.degrees(2 * np.arctan(h / (2 * K[1, 1])))
    quality = "foarte buna" if rms < 0.5 else ("acceptabila" if rms < 1.0 else "slaba - repeta cu imagini mai clare")
    print(f"\nEroare RMS de reproiectie: {rms:.3f} px ({quality})")
    worst = int(np.argmax(per_view))
    print(f"Cea mai slaba captura: #{worst + 1} ({per_view[worst]:.2f} px)")
    print(f"fx={K[0, 0]:.1f}  fy={K[1, 1]:.1f}  cx={K[0, 2]:.1f}  cy={K[1, 2]:.1f}")
    print(f"Camp vizual: {hfov:.1f} x {vfov:.1f} grade")
    print("Distorsiune (k1, k2, p1, p2, k3): " + ", ".join(f"{d:+.4f}" for d in dist[:5]))
    CameraIntrinsics(K, dist, w, h, calibrated=True).save(out, rms)
    print(f"Salvat in {out}. main.py il incarca automat.")


def from_images(args):
    pattern = (args.cols, args.rows)
    files = sorted(glob.glob(args.images))
    if not files:
        print(f"Nicio imagine gasita pentru '{args.images}'")
        return 1
    obj = board_points(pattern, args.square_mm / 1000.0)
    obj_list, img_list, size = [], [], None
    for f in files:
        img = cv2.imread(f)
        if img is None:
            print(f"  {f}: nu pot citi imaginea")
            continue
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        if size is None:
            size = gray.shape[::-1]
        elif gray.shape[::-1] != size:
            print(f"  {f}: alta rezolutie, o sar")
            continue
        corners = find_corners(gray, pattern, accurate=True)
        print(f"  {f}: {'tabla gasita' if corners is not None else 'tabla NEGASITA'}")
        if corners is not None:
            obj_list.append(obj)
            img_list.append(corners)
    if len(img_list) < 5:
        print(f"Doar {len(img_list)} imagini bune; ai nevoie de cel putin 5 (ideal 15-25).")
        return 1
    report_and_save(*calibrate(obj_list, img_list, size, args.full_model), size, args.out)
    return 0


def live(args):
    pattern = (args.cols, args.rows)
    obj = board_points(pattern, args.square_mm / 1000.0)
    cap = open_camera(args.camera, args.width, args.height)
    obj_list, img_list, signatures = [], [], []
    prev, last_capture, flash_until = None, 0.0, 0.0
    size = None
    coverage = None
    print("Arata tabla camerei. Captura e automata; 'c' = calibreaza acum, 'q' = iesire.")
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                continue
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            h, w = gray.shape
            size = (w, h)
            if coverage is None:
                coverage = np.zeros((h, w, 3), np.uint8)
            corners = find_corners(gray, pattern)
            view = cv2.addWeighted(frame, 1.0, coverage, 0.6, 0)
            status, color = "Tabla negasita", (0, 190, 255)
            now = time.monotonic()
            if corners is not None:
                cv2.drawChessboardCorners(view, pattern, corners, True)
                still = prev is not None and prev.shape == corners.shape and \
                    float(np.max(np.abs(prev - corners))) < 1.5
                sig = view_signature(corners, pattern, w, h)
                novel = not signatures or min(np.linalg.norm(sig - s) for s in signatures) > 0.15
                if not novel:
                    status, color = "Pozitie deja capturata - muta/inclina tabla", (200, 200, 200)
                elif not still:
                    status, color = "Tine tabla nemiscata...", (0, 220, 255)
                elif now - last_capture > 0.8:
                    obj_list.append(obj)
                    img_list.append(corners.copy())
                    signatures.append(sig)
                    last_capture, flash_until = now, now + 0.15
                    for p in corners.reshape(-1, 2):
                        cv2.circle(coverage, (int(p[0]), int(p[1])), 3, (0, 200, 0), -1)
                    if args.save_frames:
                        cv2.imwrite(f"{args.save_frames}/calib_{len(img_list):02d}.png", frame)
                    print(f"Captura {len(img_list)}/{args.count}")
                if status == "Tabla negasita":
                    status, color = "Tabla gasita", (90, 215, 90)
            prev = corners
            if now < flash_until:
                view = cv2.addWeighted(view, 0.5, np.full_like(view, 255), 0.5, 0)
            draw_text(view, f"Capturi: {len(img_list)}/{args.count}   {status}", (10, 22), color, 0.55)
            draw_text(view, "Acopera tot cadrul (zonele verzi), inclina tabla. c = calibreaza, q = iesire",
                      (10, h - 12), (220, 220, 220), 0.45)
            cv2.imshow(WINDOW, view)
            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q")):
                break
            if len(img_list) >= args.count or (key == ord("c") and len(img_list) >= 5):
                print("Calculez calibrarea...")
                report_and_save(*calibrate(obj_list, img_list, size, args.full_model), size, args.out)
                return 0
    finally:
        cap.release()
        cv2.destroyAllWindows()
    print("Calibrare anulata.")
    return 1


def main(argv=None):
    args = parse_args(argv)
    try:
        return from_images(args) if args.images else live(args)
    except RuntimeError as exc:
        print(f"Eroare: {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
