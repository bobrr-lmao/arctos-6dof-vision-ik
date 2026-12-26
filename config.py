"""
Configurația proiectului: brațul robotic (tabel DH), poziția camerei față de robot,
setările IK, ale urmăririi țintei și ale detectoarelor.

Pentru brațul tău: copiază presetul "desktop6", pune lungimile reale ale
segmentelor (în metri) și limitele articulațiilor (în grade), dă-i un nume nou
și rulează cu  python main.py --robot <nume>.

Convenții: cadrul lumii = baza robotului, așezată pe masă, cu x înainte,
y spre stânga și z în sus. Masa este planul z = 0.
"""
import numpy as np

# ---------------------------------------------------------------------------
# Brațe robotice
# ---------------------------------------------------------------------------
# Fiecare articulație: (nume, a [m], alpha [grade], d [m], offset [grade], q_min [grade], q_max [grade])
#   unghiul DH folosit este theta = q + offset.
#
# convention = "standard" (Spong/Siciliano):  T_i = Rz(theta_i)·Tz(d_i)·Tx(a_i)·Rx(alpha_i)
# convention = "modified" (Craig):            T_i = Rx(alpha_{i-1})·Tx(a_{i-1})·Rz(theta_i)·Tz(d_i)
#   (la "modified", fiecare rând conține a_{i-1}, alpha_{i-1}, d_i, offset_i, ca în tabelele lui Craig)
# convention = "urdf": fiecare articulație e (nume, xyz [m], rpy [grade], axa, q_min, q_max),
#   exact ca elementele <joint> dintr-un URDF. Alternativ, poți citi direct un fișier:
#   "urdf_file": "robot.urdf", "tip_link": "gripper", "limits_deg": [(min, max), ...]
# tracking: valori din TRACKING care se schimbă doar pentru acest braț.
#
# camera_eye / camera_look_at: unde e webcam-ul față de baza robotului (m) și spre ce
#   punct privește. Implicit camera stă în spatele și deasupra brațului („peste umăr”),
#   deci ce ții în fața webcam-ului ajunge în fața robotului.
# workspace_scale: înmulțește distanțele văzute de cameră. Lasă 1.0 pentru un robot
#   real; e util doar în simulare, pentru brațe mult mai mari decât spațiul din fața camerei.

ROBOTS = {
    # ARCTOS: braț DIY open-source cu motoare pas cu pas (https://arctosrobotics.com).
    # Geometria e cea din URDF-ul oficial (github.com/Arctos-Robotics/ROS,
    # arctos_urdf_description/urdf/arctos.urdf): pentru fiecare articulație,
    # originea față de articulația anterioară și axa de rotație.
    # În poziția zero („home” din configurația MoveIt oficială) brațul stă în L:
    # umărul vertical, antebrațul orizontal în față, gripperul drept înainte.
    "arctos": {
        "description": "Arctos 6 DOF, motoare pas cu pas (raza ~60 cm)",
        "convention": "urdf",
        "joints": [
            # Limitele sunt ESTIMĂRI (URDF-ul oficial nu le dă): verifică-le pe brațul tău!
            # nume            origine xyz [m]                       rpy [°]   axa          min [°] max [°]
            ("baza (X)",      (0.0, 0.000529, 0.111),               (0, 0, 0), (0, 0, 1),  -150.0, 150.0),
            ("umar (Y)",      (-0.05713, -0.020885, 0.178378),      (0, 0, 0), (1, 0, 0),   -90.0,  90.0),
            ("cot (Z)",       (0.10013, 0.001311, 0.261007),        (0, 0, 0), (-1, 0, 0),  -70.0, 120.0),
            ("antebrat (A)",  (-0.042999, -0.139695, 0.021705),     (0, 0, 0), (0, 1, 0),  -180.0, 180.0),
            ("incheietura",   (-0.039012, -0.121187, -0.001774),    (0, 0, 0), (-1, 0, 0), -100.0, 100.0),
            ("rot. gripper",  (0.039204, -0.033835, 0.0),           (0, 0, 0), (0, 1, 0),  -180.0, 180.0),
            # Ultimele două sunt mișcate împreună de motoarele B și C (încheietură diferențială).
        ],
        # Vârful sculei: centrul degetelor gripperului, ~7 cm în fața ultimei articulații
        # (măsurat pe modelele 3D oficiale). Axa z a sculei = direcția în care „privește”
        # gripperul; axa x = „sus” când rot. gripper e la 0 (așa e aliniat cu markerul).
        "tool": {"xyz": (0.0, -0.07, 0.0), "rpy_deg": (90.0, -90.0, 0.0)},
        "home_deg": [0, 0, 0, 0, 0, 0],
        "base_yaw_deg": 90.0,          # în URDF brațul privește spre -y; îl întoarcem spre +x
        "camera_eye": (-0.10, 0.0, 0.75),
        "camera_look_at": (0.60, 0.0, 0.30),
        "workspace_scale": 1.4,        # webcam: 30-50 cm în fața camerei -> 40-70 cm în fața robotului
        "demo_table_center": (0.40, 0.0),
        "demo_speed": 0.5,             # în --demo ținta se mișcă mai încet: brațul real e lent
        "view_center": (0.22, 0.0, 0.40),
        "view_distance": 1.8,
        # Viteze ca ale brațului real: setările GRBL oficiale Arctos au 1000 unități/min
        # (~16 grade/s) pe axe. Dacă mărești $110-$115 în GRBL, poți mări și valorile de aici.
        "tracking": {"max_joint_speed_deg": [15, 15, 15, 15, 15, 15]},
    },
    "desktop6": {
        "description": "Brat de birou 6 DOF cu incheietura sferica (raza ~41 cm)",
        "convention": "standard",
        "joints": [
            # nume            a      alpha    d      offset   q_min   q_max
            ("baza",         0.000, -90.0, 0.100,    0.0, -170.0, 170.0),
            ("umar",         0.150,   0.0, 0.000,  -90.0,  -90.0, 110.0),
            ("cot",          0.000, -90.0, 0.000,    0.0, -135.0, 135.0),
            ("rot_antebrat", 0.000,  90.0, 0.150,    0.0, -180.0, 180.0),
            ("incheietura",  0.000, -90.0, 0.000,    0.0, -120.0, 120.0),
            ("rot_flansa",   0.000,   0.0, 0.060,    0.0, -180.0, 180.0),
        ],
        "tool_length": 0.050,          # flanșă -> vârful gripperului, pe axa z a flanșei
        "home_deg": [0, 0, 0, 0, 90, 0],
        "base_yaw_deg": 0.0,
        "camera_eye": (-0.10, 0.0, 0.35),
        "camera_look_at": (0.30, 0.0, 0.12),
        "workspace_scale": 1.0,
        "demo_table_center": (0.22, 0.0),   # pe unde se rostogolește mingea în --demo
        "view_center": (0.10, 0.0, 0.15),   # punctul în jurul căruia se rotește vizualizarea 3D
        "view_distance": 0.95,
    },
    # Exemplu de braț industrial (Universal Robots UR5, parametri DH oficiali).
    "ur5": {
        "description": "Universal Robots UR5 (raza ~85 cm)",
        "convention": "standard",
        "joints": [
            ("baza",        0.00000,  90.0, 0.089159, 0.0, -360.0, 360.0),
            ("umar",       -0.42500,   0.0, 0.000000, 0.0, -360.0, 360.0),
            ("cot",        -0.39225,   0.0, 0.000000, 0.0, -180.0, 180.0),
            ("incheietura1", 0.0000,  90.0, 0.109150, 0.0, -360.0, 360.0),
            ("incheietura2", 0.0000, -90.0, 0.094650, 0.0, -360.0, 360.0),
            ("incheietura3", 0.0000,   0.0, 0.082300, 0.0, -360.0, 360.0),
        ],
        "tool_length": 0.10,
        "home_deg": [0, -90, 90, -90, -90, 0],
        "base_yaw_deg": 180.0,         # zero-ul UR5 privește spre -x; îl întoarcem spre cameră
        "camera_eye": (-0.10, 0.0, 0.80),
        "camera_look_at": (0.70, 0.0, 0.30),
        "workspace_scale": 2.0,
        "demo_table_center": (0.45, 0.0),
        "view_center": (0.30, 0.0, 0.30),
        "view_distance": 1.9,
    },
}

DEFAULT_ROBOT = "arctos"

# ---------------------------------------------------------------------------
# Cinematica inversă
# ---------------------------------------------------------------------------
IK = {
    "pos_tol": 0.0005,          # 0.5 mm
    "rot_tol_deg": 0.5,
    "max_iters": 100,
    "rot_weight": 0.25,         # [m/rad] importanța orientării față de poziție
    "max_restarts": 8,          # reporniri din puncte aleatoare dacă nu converge
    "time_budget_ms": 25.0,     # timp maxim pe cadru pentru reporniri
}

# ---------------------------------------------------------------------------
# Urmărirea țintei și siguranță
# ---------------------------------------------------------------------------
TRACKING = {
    "default_mode": "pose",     # "pose" (poziție + orientare), "down" (gripper în jos), "position"
    "standoff": 0.03,           # gripperul se oprește la 3 cm de țintă
    "max_joint_speed_deg": 120.0,  # viteza maximă a articulațiilor (deg/s)
    "lost_timeout": 0.5,        # după cât timp (s) fără detecție ținta e „pierdută”
    "table_z": 0.0,             # înălțimea mesei în cadrul bazei
    "min_height": 0.02,         # vârful sculei nu coboară sub 2 cm deasupra mesei
    # Filtrul One Euro pentru poziția țintei (mai mic = mai neted, dar cu întârziere mai mare)
    "filter_min_cutoff": 1.5,
    "filter_beta": 2.0,
    "filter_rot_cutoff": 3.0,
}

# Orientarea sculei față de markerul ArUco în modul "pose": coloanele sunt axele x, y, z
# ale sculei exprimate în cadrul markerului. Axa z a sculei intră în marker (gripperul
# „privește” markerul), iar axa x a sculei e paralelă cu axa y a markerului.
R_TOOL_IN_MARKER = np.array([[0.0, 1.0, 0.0],
                             [1.0, 0.0, 0.0],
                             [0.0, 0.0, -1.0]])

# Orientarea „gripper în jos” (modul "down"): axa z a sculei spre masă.
R_TOOL_DOWN = np.array([[1.0, 0.0, 0.0],
                        [0.0, -1.0, 0.0],
                        [0.0, 0.0, -1.0]])

# ---------------------------------------------------------------------------
# Computer vision
# ---------------------------------------------------------------------------
VISION = {
    "aruco_dictionary": "DICT_4X4_50",
    "marker_size": 0.06,        # latura pătratului NEGRU al markerului, în metri (măsoar-o!)
    "default_hfov_deg": 65.0,   # câmpul vizual orizontal estimat, dacă nu ai calibrat camera
    "calibration_file": "camera_calib.json",
    # Obiect colorat (de ex. o minge de tenis, ~6.7 cm)
    "ball_diameter": 0.067,
    "hsv_low": (25, 80, 80),    # galben-verde (minge de tenis); click pe obiect ca să-l schimbi
    "hsv_high": (45, 255, 255),
    # Detector YOLO (opțional, necesită: pip install ultralytics)
    "yolo_model": "yolo11n.pt",
    "yolo_classes": {           # clasă COCO -> lățimea reală aproximativă (m)
        "bottle": 0.07,
        "cup": 0.08,
        "cell phone": 0.075,
        "sports ball": 0.067,
        "apple": 0.075,
        "orange": 0.075,
    },
    "yolo_confidence": 0.4,
}

# ---------------------------------------------------------------------------
# Markerul de bază (opțional, se activează cu --base-marker-id 0)
# ---------------------------------------------------------------------------
# Un marker lipit pe masă într-un loc cunoscut față de baza robotului. Când camera
# îl vede, își calculează singură poziția față de robot, deci nu mai trebuie să
# măsori camera_eye / camera_look_at și poți muta camera oricând.
#   position: centrul markerului în cadrul robotului [m] (x înainte, y stânga)
#   yaw_deg:  -90 = latura de SUS a markerului (cum e tipărit) arată spre fața robotului (+x)
BASE_MARKER = {
    "position": (0.45, 0.0, 0.0),
    "yaw_deg": -90.0,
    "size": 0.08,               # latura pătratului negru [m]; mai mare = poziție mai precisă
}

# ---------------------------------------------------------------------------
# Brațe cu motoare pas cu pas comandate de GRBL (Arctos: Arduino Mega + firmware Arctos GRBL)
# ---------------------------------------------------------------------------
# Valoarea fiecărei axe din G-code (în grade, dacă $100-$105 din GRBL sunt pași/grad):
#     axe = sign ⊙ (mix · q_grade)
# Implicit e conversia din Arctos GUI oficial (rosjog.py): X=J1, Y=J2, Z=J3, A=J4 și
# încheietura diferențială B=(J6-J5)/2, C=(J5+J6)/2. Dacă o articulație merge invers
# decât în simulare, pune -1 la ea în "sign" (sau inversează direcția din $3 în GRBL).
GRBL = {
    "baud": 115200,
    "axes": "XYZABC",
    "mix": [
        [1, 0, 0, 0, 0.0, 0.0],
        [0, 1, 0, 0, 0.0, 0.0],
        [0, 0, 1, 0, 0.0, 0.0],
        [0, 0, 0, 1, 0.0, 0.0],
        [0, 0, 0, 0, -0.5, 0.5],
        [0, 0, 0, 0, 0.5, 0.5],
    ],
    "sign": [1, 1, 1, 1, 1, 1],
    "send_rate_hz": 10.0,          # câte comenzi de mișcare pe secundă
    "status_rate_hz": 5.0,         # câte rapoarte de stare ('?') pe secundă
    # Viteza unui jog e „vectorială” (pe toate axele deodată) [unități/min]. Limita pe
    # fiecare axă o impune oricum GRBL, din $110-$115.
    "min_feed": 30.0,
    "max_feed": 3000.0,
    "min_change_deg": 0.05,        # nu trimitem mișcări mai mici de atât
    "max_pending": 2,              # comenzi neconfirmate pe drum
    "max_planned_blocks": 3,       # mișcări în coada GRBL (dacă $10 raportează Bf)
    "rx_buffer_bytes": 200,
    # Gripperul (servo pe pinul 6 al Mega), comanda M97 din firmware-ul Arctos:
    # B = 0..499 (unghi * 1.38), T = timpul mișcării. Valori din documentația Arctos.
    "gripper_open": "M97 B120 T0.2",
    "gripper_close": "M97 B40 T0.2",
}

# ---------------------------------------------------------------------------
# Trimiterea unghiurilor către un braț real (servo-uri prin port serial)
# ---------------------------------------------------------------------------
# unghi_servo = centru + directie * unghi_IK, apoi limitat la [min, max]
SERVO = {
    "center_deg": [90, 90, 90, 90, 90, 90],
    "direction": [1, 1, 1, 1, 1, 1],
    "min_deg": [0, 0, 0, 0, 0, 0],
    "max_deg": [180, 180, 180, 180, 180, 180],
    "send_rate_hz": 30.0,
}
