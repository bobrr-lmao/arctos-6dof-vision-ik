"""
Generează materialele de tipărit: markerele ArUco și tabla de șah pentru calibrare.

  python generate_markers.py

Creează în folderul "markere/":
  markere.pdf          3 pagini A4, la dimensiunea reală (desen vectorial, margini perfect clare):
                         1. markerul țintă (ID 1) + o riglă de 100 mm pentru verificarea scării
                         2. markerul de bază (ID 0), cu săgeata spre fața robotului
                         3. tabla de șah pentru calibrare (9x6 colțuri interioare, pătrate de 25 mm)
  marker_id1.png, marker_id0_baza.png, tabla_sah.png
                       aceleași, ca imagini (le poți afișa și pe telefon)

IMPORTANT: tipărește la scara 100% ("Actual size"), NU "Fit to page", apoi
măsoară rigla și latura pătratului negru. Dacă nu are exact valoarea așteptată,
pune valoarea măsurată în config.VISION["marker_size"] sau dă --marker-size.
"""
from __future__ import annotations

import argparse
import os
import zlib

import cv2
import numpy as np

import config
from vision import make_marker_image

MM = 72.0 / 25.4                 # puncte PDF pe milimetru
A4_W, A4_H = 210.0, 297.0        # mm


class PdfPage:
    """O pagină A4 desenată în milimetri, cu originea în colțul din stânga-sus."""

    def __init__(self):
        self.ops = []

    def _xy(self, x, y):
        return x * MM, (A4_H - y) * MM

    def rect(self, x, y, w, h, gray=0.0):
        self.rects([(x, y, w, h)], gray)

    def rects(self, boxes, gray=0.0):
        """Mai multe dreptunghiuri umplute dintr-o singură operație: celulele vecine
        se unesc perfect, fără linii subțiri între ele."""
        parts = []
        for x, y, w, h in boxes:
            X, Y = self._xy(x, y + h)
            parts.append(f"{X:.3f} {Y:.3f} {w * MM:.3f} {h * MM:.3f} re")
        if parts:
            self.ops.append(f"{gray:.3f} g " + " ".join(parts) + " f")

    def frame(self, x, y, w, h, gray=0.6, width_mm=0.2, dash=False):
        X, Y = self._xy(x, y + h)
        d = "[2 2] 0 d" if dash else "[] 0 d"
        self.ops.append(f"{gray:.3f} G {width_mm * MM:.3f} w {d} {X:.3f} {Y:.3f} {w * MM:.3f} {h * MM:.3f} re S")

    def line(self, x1, y1, x2, y2, width_mm=0.3, gray=0.0):
        X1, Y1 = self._xy(x1, y1)
        X2, Y2 = self._xy(x2, y2)
        self.ops.append(f"{gray:.3f} G {width_mm * MM:.3f} w [] 0 d {X1:.3f} {Y1:.3f} m {X2:.3f} {Y2:.3f} l S")

    def polygon(self, pts, gray=0.0):
        coords = [self._xy(x, y) for x, y in pts]
        path = f"{coords[0][0]:.3f} {coords[0][1]:.3f} m " + " ".join(
            f"{X:.3f} {Y:.3f} l" for X, Y in coords[1:]) + " h f"
        self.ops.append(f"{gray:.3f} g {path}")

    def text(self, x, y, s, size_pt=10, bold=False, gray=0.0):
        """Text ASCII (fonturile standard PDF nu au ă, ș, ț)."""
        X, Y = self._xy(x, y)
        s = s.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        font = "F2" if bold else "F1"
        self.ops.append(f"BT {gray:.3f} g /{font} {size_pt} Tf {X:.3f} {Y:.3f} Td ({s}) Tj ET")

    def text_center(self, cx, y, s, size_pt=10, bold=False):
        # Lățime aproximativă pentru Helvetica: ~0.5 em pe caracter.
        w = len(s) * size_pt * 0.5 / MM
        self.text(cx - w / 2.0, y, s, size_pt, bold)

    def aruco(self, x, y, side_mm, dictionary, marker_id):
        """Markerul ca pătrățele vectoriale: celule negre exacte, fără pixeli."""
        cells = marker_cells(dictionary)
        bits = make_marker_image(dictionary, marker_id, side_px=cells)   # exact 1 px pe celulă
        c = side_mm / cells
        self.rects([(x + k * c, y + r * c, c, c)
                    for r in range(cells) for k in range(cells) if bits[r, k] < 128])

    def content(self) -> bytes:
        return ("\n".join(self.ops) + "\n").encode("latin-1")


def marker_cells(dictionary: str) -> int:
    """Câte celule are latura unui marker: biții de date + chenarul negru (1 celulă pe fiecare parte)."""
    aruco = cv2.aruco
    d = aruco.getPredefinedDictionary(getattr(aruco, dictionary))
    return int(d.markerSize) + 2


def write_pdf(path, pages):
    """Scrie un PDF minimal (fără biblioteci externe) cu paginile date."""
    objects = []

    def add(data: bytes) -> int:
        objects.append(data)
        return len(objects)

    catalog = add(b"")                 # 1, completat la final
    pages_id = add(b"")                # 2, completat la final
    f1 = add(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>")
    f2 = add(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold /Encoding /WinAnsiEncoding >>")
    kids = []
    for page in pages:
        data = zlib.compress(page.content())
        stream = add(b"<< /Length %d /Filter /FlateDecode >>\nstream\n" % len(data) + data + b"\nendstream")
        kids.append(add((f"<< /Type /Page /Parent {pages_id} 0 R /MediaBox [0 0 {A4_W * MM:.2f} {A4_H * MM:.2f}] "
                         f"/Resources << /Font << /F1 {f1} 0 R /F2 {f2} 0 R >> >> "
                         f"/Contents {stream} 0 R >>").encode("latin-1")))
    objects[catalog - 1] = f"<< /Type /Catalog /Pages {pages_id} 0 R >>".encode("latin-1")
    objects[pages_id - 1] = (f"<< /Type /Pages /Kids [{' '.join(f'{k} 0 R' for k in kids)}] "
                             f"/Count {len(kids)} >>").encode("latin-1")

    out = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
    offsets = []
    for i, obj in enumerate(objects, start=1):
        offsets.append(len(out))
        out += f"{i} 0 obj\n".encode("latin-1") + obj + b"\nendobj\n"
    xref = len(out)
    out += f"xref\n0 {len(objects) + 1}\n".encode("latin-1")
    out += b"0000000000 65535 f \n"
    for off in offsets:
        out += f"{off:010d} 00000 n \n".encode("latin-1")
    out += (f"trailer\n<< /Size {len(objects) + 1} /Root {catalog} 0 R >>\n"
            f"startxref\n{xref}\n%%EOF\n").encode("latin-1")
    with open(path, "wb") as f:
        f.write(out)


def ruler(page, x, y, length_mm=100):
    page.line(x, y, x + length_mm, y, 0.35)
    for k in range(0, length_mm + 1, 5):
        tick = 4 if k % 10 == 0 else 2
        page.line(x + k, y, x + k, y - tick, 0.25)
    page.text(x, y + 5, f"{length_mm} mm - masoara aceasta rigla: daca nu are exact {length_mm} mm,", 8)
    page.text(x, y + 9, "imprimanta a scalat pagina (printeaza la 100%, 'Actual size').", 8)


def page_target(dictionary, marker_id, size_mm):
    p = PdfPage()
    x, y = (A4_W - size_mm) / 2.0, 45.0
    p.text_center(A4_W / 2, 20, f"Marker tinta ArUco - ID {marker_id}", 16, bold=True)
    p.text_center(A4_W / 2, 28, f"{dictionary}, latura patratului negru = {size_mm:g} mm", 10)
    m = 8.0
    p.frame(x - m, y - m, size_mm + 2 * m, size_mm + 2 * m, gray=0.75, dash=True)
    p.aruco(x, y, size_mm, dictionary, marker_id)
    yy = y + size_mm + m + 14
    for line in ["Decupeaza pe linia punctata (pastreaza marginea alba!) si lipeste pe un carton.",
                 "Tine markerul in fata camerei, la 25-60 cm. Bratul il urmareste in pozitie si orientare.",
                 "Masoara latura patratului negru si pune valoarea in config.VISION['marker_size'] (metri)."]:
        p.text(20, yy, line, 9)
        yy += 6
    ruler(p, 20, 270)
    return p


def page_base(dictionary, marker_id, size_mm, position_m, yaw_deg):
    p = PdfPage()
    cx = A4_W / 2.0
    x, y = cx - size_mm / 2.0, 95.0
    p.text_center(cx, 20, f"Marker de baza - ID {marker_id}", 16, bold=True)
    p.text_center(cx, 28, f"{dictionary}, latura patratului negru = {size_mm:g} mm", 10)
    # săgeata spre fața robotului (latura de sus a markerului)
    top = y - 12
    p.rect(cx - 1.2, top - 30, 2.4, 30)
    p.polygon([(cx, top - 42), (cx - 7, top - 28), (cx + 7, top - 28)])
    p.text_center(cx, top - 47, "FATA ROBOTULUI (+x)", 11, bold=True)
    m = 8.0
    p.frame(x - m, y - m, size_mm + 2 * m, size_mm + 2 * m, gray=0.75, dash=True)
    p.aruco(x, y, size_mm, dictionary, marker_id)
    yy = y + size_mm + m + 14
    px, py, pz = (v * 1000 for v in position_m)
    lines = ["Lipeste markerul plat pe masa, cu sageata spre fata robotului (directia in care",
             "bratul se intinde cand baza e la 0 grade).",
             f"Centrul markerului: x = {px:.0f} mm in fata axei bazei, y = {py:.0f} mm (stanga +), pe masa.",
             f"(config.BASE_MARKER: position = ({position_m[0]:g}, {position_m[1]:g}, {position_m[2]:g}),"
             f" yaw_deg = {yaw_deg:g})",
             "Pornire: python main.py --base-marker-id 0",
             "Camera isi calculeaza singura pozitia fata de robot cat timp vede acest marker."]
    for line in lines:
        p.text(20, yy, line, 9)
        yy += 6
    ruler(p, 20, 270)
    return p


def page_chessboard(cols=9, rows=6, square_mm=25.0):
    p = PdfPage()
    nx, ny = cols + 1, rows + 1            # pătrate
    # Tabla stă „în picioare” pe A4: latura scurtă a tablei pe lățimea foii.
    sq_w, sq_h = min(nx, ny), max(nx, ny)
    W, H = sq_w * square_mm, sq_h * square_mm
    x0, y0 = (A4_W - W) / 2.0, (A4_H - H) / 2.0 + 4
    p.text_center(A4_W / 2, 12, f"Tabla de calibrare: {cols}x{rows} colturi interioare, patrate de {square_mm:g} mm", 10,
                  bold=True)
    p.rects([(x0 + c * square_mm, y0 + r * square_mm, square_mm, square_mm)
             for r in range(sq_h) for c in range(sq_w) if (r + c) % 2 == 0])
    p.text(x0, y0 + H + 7, f"Lipeste pe un carton perfect plan. Masoara un patrat; daca nu are {square_mm:g} mm,"
                           " foloseste --square-mm.", 8)
    p.text(x0, y0 + H + 11, "Apoi: python calibrate_camera.py", 8)
    return p


def png_marker(dictionary, marker_id, px=600, label=None):
    m = make_marker_image(dictionary, marker_id, px)
    pad = px // 4
    img = cv2.copyMakeBorder(m, pad, pad + (40 if label else 0), pad, pad, cv2.BORDER_CONSTANT, value=255)
    if label:
        cv2.putText(img, label, (pad, img.shape[0] - 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, 0, 2, cv2.LINE_AA)
    return img


def png_chessboard(cols=9, rows=6, square_px=80):
    nx, ny = cols + 1, rows + 1
    board = np.kron((np.indices((ny, nx)).sum(axis=0) % 2), np.ones((square_px, square_px)))
    board = (255 * board).astype(np.uint8)  # colțul stânga-sus negru = 0
    board = 255 - board
    return cv2.copyMakeBorder(board, square_px, square_px, square_px, square_px, cv2.BORDER_CONSTANT, value=255)


def main(argv=None):
    v, bm = config.VISION, config.BASE_MARKER
    ap = argparse.ArgumentParser(description="Genereaza markerele ArUco si tabla de sah.")
    ap.add_argument("--out", default="markere", help="folderul de iesire")
    ap.add_argument("--target-id", type=int, default=1)
    ap.add_argument("--base-id", type=int, default=0)
    ap.add_argument("--marker-mm", type=float, default=v["marker_size"] * 1000)
    ap.add_argument("--base-mm", type=float, default=bm["size"] * 1000)
    ap.add_argument("--square-mm", type=float, default=25.0)
    args = ap.parse_args(argv)

    d = v["aruco_dictionary"]
    os.makedirs(args.out, exist_ok=True)
    pages = [page_target(d, args.target_id, args.marker_mm),
             page_base(d, args.base_id, args.base_mm, bm["position"], bm["yaw_deg"]),
             page_chessboard(9, 6, args.square_mm)]
    pdf = os.path.join(args.out, "markere.pdf")
    write_pdf(pdf, pages)
    cv2.imwrite(os.path.join(args.out, f"marker_id{args.target_id}.png"),
                png_marker(d, args.target_id, label=f"ArUco {d} ID {args.target_id}"))
    cv2.imwrite(os.path.join(args.out, f"marker_id{args.base_id}_baza.png"),
                png_marker(d, args.base_id, label=f"Baza: ID {args.base_id} (sus = fata robotului)"))
    cv2.imwrite(os.path.join(args.out, "tabla_sah.png"), png_chessboard())
    print(f"Gata: {pdf} (+ imagini PNG) in folderul '{args.out}'.")
    print("Printeaza la scara 100% ('Actual size') si verifica rigla de 100 mm.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
