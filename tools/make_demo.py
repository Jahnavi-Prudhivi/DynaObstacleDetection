"""Turn the final rendered alert video into a presentable demo video.

    .venv1/bin/python tools/make_demo.py ["/path/to/Final vid.mov"]  ->  outputs/demo/dynaobstacle_demo.mp4

Input: the concatenated alert video (1616x750, 3 fps): KITTI drive 2011_09_26 frames 100-296,
then Nexar clip 00046 frames 119-214 (stretched to the KITTI size; un-stretched here).
Adds a title card, the pipeline, a "how to read the screen" guide, chapter cards, captions,
slow motion + a freeze frame at the warning, a results card and credits. 1920x1080, 30 fps.
"""
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
SRC_VIDEO = Path(sys.argv[1]) if len(sys.argv) > 1 else Path.home() / 'Desktop' / 'Final vid.mov'
OUT = ROOT / 'outputs' / 'demo' / 'dynaobstacle_demo.mp4'

W, H, FPS = 1920, 1080, 30
VID_H = 891                       # video area; caption band below
KITTI_FRAMES = range(100, 297)    # source indices 0..196
NEXAR_FRAMES = range(119, 215)    # source indices 197..292
NEXAR_SRC_ASPECT = 1779 / 1074    # aspect of the original Nexar render
SLOWMO = range(186, 211)          # Nexar frames shown at half speed
FREEZE_AT, FREEZE_S = 193, 3.5    # first confirmed CRITICAL frame (0.6 s before the event at 199)

BG = (24, 20, 17)                 # BGR, near-black blue
PANEL = (36, 31, 27)
TEXT = (245, 245, 245)
DIM = (175, 170, 165)
GREEN, ORANGE, RED, BLUE = (87, 197, 90), (0, 165, 255), (48, 49, 232), (230, 170, 60)

FONT_FILE = '/System/Library/Fonts/Avenir Next.ttc'
FACE = {'bold': 0, 'demi': 2, 'medium': 5, 'regular': 7, 'heavy': 8}
_fonts = {}


def font(size, face='medium'):
    key = (size, face)
    if key not in _fonts:
        _fonts[key] = ImageFont.truetype(FONT_FILE, size, index=FACE[face])
    return _fonts[key]


def rgb(c):
    return (c[2], c[1], c[0])


def draw_text(img, txt, xy, size, color=TEXT, face='medium', anchor='la', alpha=1.0, max_w=None, spacing=10):
    """PIL text onto a BGR image (in place). Wraps to max_w. Returns the bottom y."""
    f = font(size, face)
    lines = []
    for para in txt.split('\n'):
        if max_w is None:
            lines.append(para)
            continue
        cur = ''
        for word in para.split(' '):
            trial = (cur + ' ' + word).strip()
            if f.getlength(trial) <= max_w:
                cur = trial
            else:
                lines.append(cur)
                cur = word
        lines.append(cur)
    x, y = xy
    asc, desc = f.getmetrics()
    lh = asc + desc + spacing
    total_h = lh * len(lines) - spacing
    if anchor[1] == 'm':
        y -= total_h // 2
    widths = [f.getlength(l) for l in lines]
    bw = int(max(widths)) + 8
    x0 = x - (bw // 2 if anchor[0] == 'm' else bw if anchor[0] == 'r' else 0)
    y0 = max(0, y)
    patch = img[y0:y0 + total_h + desc + 8, max(0, x0):max(0, x0) + bw]
    if patch.size == 0:
        return y + total_h
    pil = Image.fromarray(patch[:, :, ::-1].copy())
    d = ImageDraw.Draw(pil)
    for i, l in enumerate(lines):
        lx = {'l': 0, 'm': (bw - widths[i]) / 2, 'r': bw - widths[i]}[anchor[0]]
        d.text((lx, i * lh + (y - y0)), l, font=f, fill=rgb(color))
    new = np.asarray(pil)[:, :, ::-1]
    patch[:] = (alpha * new + (1 - alpha) * patch).astype(np.uint8) if alpha < 1 else new
    return y + total_h


def fade(img, a):
    return (img.astype(np.float32) * a).astype(np.uint8) if a < 1 else img


def rounded_rect(img, p0, p1, color, r=18, thickness=-1):
    x0, y0 = p0
    x1, y1 = p1
    if thickness < 0:
        cv2.rectangle(img, (x0 + r, y0), (x1 - r, y1), color, -1)
        cv2.rectangle(img, (x0, y0 + r), (x1, y1 - r), color, -1)
        for cx, cy in ((x0 + r, y0 + r), (x1 - r, y0 + r), (x0 + r, y1 - r), (x1 - r, y1 - r)):
            cv2.circle(img, (cx, cy), r, color, -1, cv2.LINE_AA)
    else:
        for a, b in (((x0 + r, y0), (x1 - r, y0)), ((x0 + r, y1), (x1 - r, y1)),
                     ((x0, y0 + r), (x0, y1 - r)), ((x1, y0 + r), (x1, y1 - r))):
            cv2.line(img, a, b, color, thickness, cv2.LINE_AA)
        for (cx, cy), ang in (((x0 + r, y0 + r), 180), ((x1 - r, y0 + r), 270),
                              ((x0 + r, y1 - r), 90), ((x1 - r, y1 - r), 0)):
            cv2.ellipse(img, (cx, cy), (r, r), ang, 0, 90, color, thickness, cv2.LINE_AA)


def backdrop(frame):
    """Blurred, darkened video frame as a card background."""
    b = cv2.resize(frame, (W, H))
    b = cv2.GaussianBlur(b, (0, 0), 25)
    return (b.astype(np.float32) * 0.25 + np.array(BG, np.float32) * 0.55).astype(np.uint8)


class Writer:
    def __init__(self, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'avc1'), FPS, (W, H))
        if not self.w.isOpened():
            self.w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'mp4v'), FPS, (W, H))
        self.n = 0

    def put(self, img, count=1):
        for _ in range(count):
            self.w.write(img)
            self.n += 1

    def card(self, render, seconds, fade_s=0.5):
        """render(t) -> image; fades in and out over fade_s."""
        n = int(seconds * FPS)
        nf = int(fade_s * FPS)
        for i in range(n):
            a = min(1.0, (i + 1) / nf, (n - i) / nf) if nf else 1.0
            self.put(fade(render(i / FPS), a))

    def close(self):
        self.w.release()


# ---------------------------------------------------------------- cards
def title_card(bg):
    def render(t):
        img = bg.copy()
        cv2.rectangle(img, (W // 2 - 60, 330), (W // 2 + 60, 336), GREEN, -1)
        draw_text(img, 'Dynamic Obstacle Detection', (W // 2, 360), 96, TEXT, 'bold', 'ma')
        draw_text(img, 'Collision warning from a single camera', (W // 2, 500), 46, DIM, 'medium', 'ma')
        draw_text(img, 'Group 21  ·  Lana Atiya & Jahnavi Prudhivi', (W // 2, 660), 38, TEXT, 'demi', 'ma')
        draw_text(img, 'Computer Vision Course Project', (W // 2, 720), 32, DIM, 'regular', 'ma')
        return img
    return render


STAGES = [('Camera', 'one monocular\ndashcam'), ('Detection', 'YOLO11'), ('Tracking', 'ByteTrack\nIDs'),
          ("Bird's-eye", 'ground-plane\nhomography'), ('Filtering', 'robust\nKalman filter'),
          ('Prediction', '3-second\npaths'), ('Risk', 'time-to-collision\n+ path conflict'),
          ('Alert', 'risk level +\nsteer / brake')]


def pipeline_card(bg):
    bw, gap = 196, 34
    x_start = (W - (len(STAGES) * bw + (len(STAGES) - 1) * gap)) // 2
    y0, y1 = 430, 650

    def render(t):
        img = bg.copy()
        draw_text(img, 'How it works', (W // 2, 200), 72, TEXT, 'bold', 'ma')
        draw_text(img, 'Every video frame passes through eight steps', (W // 2, 300), 36,
                  DIM, 'medium', 'ma')
        for i, (name, sub) in enumerate(STAGES):
            a = float(np.clip((t - 0.4 - i * 0.45) / 0.4, 0, 1))
            if a <= 0:
                continue
            x0 = x_start + i * (bw + gap)
            layer = img.copy()
            accent = RED if i == len(STAGES) - 1 else GREEN if i == 0 else BLUE
            rounded_rect(layer, (x0, y0), (x0 + bw, y1), PANEL)
            cv2.rectangle(layer, (x0 + 20, y0), (x0 + bw - 20, y0 + 6), accent, -1)
            draw_text(layer, str(i + 1), (x0 + bw // 2, y0 + 22), 30, accent, 'bold', 'ma')
            draw_text(layer, name, (x0 + bw // 2, y0 + 70), 29, TEXT, 'demi', 'ma', max_w=bw - 16)
            draw_text(layer, sub, (x0 + bw // 2, y0 + 130), 23, DIM, 'regular', 'ma', spacing=4)
            if i < len(STAGES) - 1:
                ax = x0 + bw + 6
                cv2.arrowedLine(layer, (ax, (y0 + y1) // 2), (ax + gap - 12, (y0 + y1) // 2), DIM, 3,
                                cv2.LINE_AA, tipLength=0.4)
            img[:] = (a * layer + (1 - a) * img).astype(np.uint8)
        if t > 4.6:
            draw_text(img, 'No LiDAR, no radar, no camera calibration needed for the dashcam clips.',
                      (W // 2, 760), 34, TEXT, 'medium', 'ma', alpha=float(min(1, (t - 4.6) / 0.5)))
        return img
    return render


def guide_card(bg, frame):
    """Annotated still: what each part of the screen shows."""
    s = 0.70
    fw, fh = int(1616 * s), int(750 * s)
    fx, fy = 70, 250
    still = cv2.resize(frame, (fw, fh), interpolation=cv2.INTER_AREA)
    regions = [  # (x0, y0, x1, y1) in source pixels, title, text
        ((0, 0, 1242, 48), 'Risk banner', 'Overall risk: SAFE, WARNING or CRITICAL, plus steer / brake advice'),
        ((0, 48, 1242, 375), 'Camera view', 'Each object: track ID, class and distance; red box = threat'),
        ((0, 375, 1242, 750), 'Track table', 'Distance, closing speed, time-to-collision (TTC) per object'),
        ((1242, 0, 1616, 750), "Bird's-eye map", 'Top-down view in metres. Blue band = our path; '
                                                  'lines = predicted paths'),
    ]
    colors = [RED, GREEN, ORANGE, BLUE]

    def render(t):
        img = bg.copy()
        draw_text(img, 'Reading the screen', (W // 2, 90), 66, TEXT, 'bold', 'ma')
        img[fy:fy + fh, fx:fx + fw] = still
        tx = fx + fw + 70
        for i, ((x0, y0, x1, y1), name, txt) in enumerate(regions):
            if t < 0.5 + i * 0.9:
                continue
            c = colors[i]
            p0 = (fx + int(x0 * s) + 3, fy + int(y0 * s) + 3)
            p1 = (fx + int(x1 * s) - 3, fy + int(y1 * s) - 3)
            cv2.rectangle(img, p0, p1, c, 4, cv2.LINE_AA)
            bx, by = p1[0] - 30, p0[1] + (17 if i == 0 else 30)     # badge in the top-right corner
            cv2.circle(img, (bx, by), 20 if i else 15, c, -1, cv2.LINE_AA)
            draw_text(img, str(i + 1), (bx, by - (14 if i else 11)), 28 if i else 20, (20, 20, 20), 'bold', 'ma')
            ty = 260 + i * 140
            cv2.circle(img, (tx + 20, ty + 22), 20, c, -1, cv2.LINE_AA)
            draw_text(img, str(i + 1), (tx + 20, ty + 3), 28, (20, 20, 20), 'bold', 'ma')
            draw_text(img, name, (tx + 60, ty), 34, TEXT, 'demi')
            draw_text(img, txt, (tx + 60, ty + 48), 25, DIM, 'regular', max_w=W - tx - 120, spacing=4)
        ly = fy + fh + 50
        x = fx
        for label, c in (('safe', GREEN), ('warning  (TTC < 3 s)', ORANGE), ('critical  (TTC < 1.5 s)', RED),
                         ('no velocity yet', (150, 150, 150))):
            cv2.rectangle(img, (x, ly + 8), (x + 28, ly + 36), c, -1)
            draw_text(img, label, (x + 40, ly), 28, TEXT, 'medium')
            x += 60 + int(font(28).getlength(label))
        return img
    return render


def chapter_card(bg, part, title, sub):
    def render(t):
        img = bg.copy()
        draw_text(img, part.upper(), (W // 2, 380), 34, GREEN, 'demi', 'ma')
        draw_text(img, title, (W // 2, 440), 84, TEXT, 'bold', 'ma')
        draw_text(img, sub, (W // 2, 580), 36, DIM, 'medium', 'ma', max_w=1500)
        return img
    return render


RESULTS = [('4 / 4', 'real crashes warned\nbefore impact'),
           ('1.5 s', 'average warning time\nbefore impact'),
           ('0', 'false alarms on the\nKITTI drive'),
           ('−54%', 'false-alarm frames after\ntuning (from 80 to 37)')]


def results_card(bg):
    tw, gap = 380, 40
    x_start = (W - (4 * tw + 3 * gap)) // 2

    def render(t):
        img = bg.copy()
        draw_text(img, 'Results', (W // 2, 180), 72, TEXT, 'bold', 'ma')
        for i, (big, small) in enumerate(RESULTS):
            a = float(np.clip((t - 0.4 - i * 0.5) / 0.4, 0, 1))
            if a <= 0:
                continue
            layer = img.copy()
            x0 = x_start + i * (tw + gap)
            rounded_rect(layer, (x0, 360), (x0 + tw, 680), PANEL)
            draw_text(layer, big, (x0 + tw // 2, 400), 104, GREEN if i != 3 else BLUE, 'bold', 'ma')
            draw_text(layer, small, (x0 + tw // 2, 560), 30, TEXT, 'medium', 'ma', spacing=6)
            img[:] = (a * layer + (1 - a) * img).astype(np.uint8)
        draw_text(img, 'Evaluated on 4 Nexar collision clips, 3 Nexar no-collision clips and KITTI drive '
                       '2011_09_26. Thresholds tuned by grid search over 486 settings.',
                  (W // 2, 760), 28, DIM, 'regular', 'ma', max_w=1500)
        return img
    return render


def credits_card(bg):
    def render(t):
        img = bg.copy()
        draw_text(img, 'Dynamic Obstacle Detection', (W // 2, 250), 64, TEXT, 'bold', 'ma')
        draw_text(img, 'Group 21  ·  Lana Atiya & Jahnavi Prudhivi', (W // 2, 350), 38, TEXT, 'demi', 'ma')
        y = 500
        for line in ['Data: KITTI raw dataset — A. Geiger, P. Lenz, C. Stiller, R. Urtasun, '
                     '"Vision meets robotics: The KITTI dataset", IJRR 2013.',
                     'Moura, Daniel C., and Zvitia, Orly. "Nexar Collison Dataset." Hugging Face, 2025, '
                     'https://huggingface.co/datasets/nexar-ai/nexar_collision_prediction. '
                     'Used under the Nexar Open Data License.',
                     'Detection: Ultralytics YOLO11  ·  Tracking: ByteTrack']:
            y = draw_text(img, line, (W // 2, y), 27, DIM, 'regular', 'ma', max_w=1500, spacing=6) + 34
        return img
    return render


# ---------------------------------------------------------------- video segments
KITTI_CAPTIONS = [
    (100, 'A single grayscale camera, no LiDAR. YOLO11 finds every vehicle and ByteTrack keeps the same ID '
          'on it from frame to frame.'),
    (125, "Each box's road contact point is projected onto the ground: the bird's-eye map on the right shows "
          'real distances in metres.'),
    (170, 'The blue band is our own path. Lines show where each object is predicted to go over the next '
          '3 seconds; ellipses show the uncertainty.'),
    (215, 'Oncoming cars close in at 20–30 m/s, but their predicted paths stay outside our lane — '
          'they are not a threat.'),
    (260, 'The car ahead (ID 3) keeps its distance, closing speed ≈ 0. Result: not a single false alarm '
          'on the whole drive.'),
]
NEXAR_CAPTIONS = [
    (119, 'A real dashcam recording from the Nexar collision dataset. No calibration: the horizon is '
          'estimated from the sizes of the cars in view.'),
    (160, 'A narrow street with parked cars on both sides. The minivan ahead (ID 90) is in our lane.'),
    (186, 'We are closing in on the minivan at about 5 m/s. Its time-to-collision is falling fast.'),
    (189, 'TTC drops below 1.5 s. Flagged (dashed box), but a warning needs 4 frames in a row '
          'before it fires — this avoids false alarms.'),
    (193, 'CRITICAL — confirmed 0.6 s before impact. Parked cars block both sides, so the advice is BRAKE, '
          'not swerve.'),
    (199, 'Impact (ground-truth collision time).'),
    (209, 'After the collision.'),
]


def caption_for(captions, k):
    cur = captions[0][1]
    for start, txt in captions:
        if k >= start:
            cur = txt
    return cur


def compose(frame_img, tag, caption, k, nexar, extra_tag=None):
    img = np.empty((H, W, 3), np.uint8)
    img[:] = BG
    if nexar:   # un-stretch to the original aspect, centre it
        vw = int(VID_H * NEXAR_SRC_ASPECT)
        img[:VID_H, (W - vw) // 2:(W + vw) // 2] = cv2.resize(frame_img, (vw, VID_H), interpolation=cv2.INTER_AREA)
    else:
        img[:VID_H] = cv2.resize(frame_img, (W, VID_H), interpolation=cv2.INTER_CUBIC)
    cv2.rectangle(img, (0, VID_H), (W, H), PANEL, -1)
    cv2.rectangle(img, (0, VID_H), (W, VID_H + 4), RED if 'CRITICAL' in caption else GREEN, -1)
    draw_text(img, tag, (40, VID_H + 26), 24, GREEN, 'demi')
    if extra_tag:
        draw_text(img, extra_tag, (W - 40, VID_H + 26), 24, ORANGE, 'demi', 'ra')
    draw_text(img, caption, (40, VID_H + 66), 36, TEXT, 'medium', max_w=W - 80, spacing=6)
    return img


def main():
    cap = cv2.VideoCapture(str(SRC_VIDEO))
    frames = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(f)
    expected = len(KITTI_FRAMES) + len(NEXAR_FRAMES)
    if len(frames) != expected:
        sys.exit(f'{SRC_VIDEO}: {len(frames)} frames, expected {expected} (KITTI 100-296 + Nexar 119-214)')
    kitti = dict(zip(KITTI_FRAMES, frames[:len(KITTI_FRAMES)]))
    nexar = dict(zip(NEXAR_FRAMES, frames[len(KITTI_FRAMES):]))

    w = Writer(OUT)
    crash_bg = backdrop(nexar[195])
    w.card(title_card(crash_bg), 5.0, 0.8)
    w.card(pipeline_card(backdrop(kitti[250])), 9.0)
    w.card(guide_card(backdrop(kitti[250]), kitti[250]), 9.0)

    w.card(chapter_card(backdrop(kitti[150]), 'Part 1', 'Normal driving',
                        'KITTI raw drive 2011_09_26 — a rural road with oncoming traffic and no collision'), 3.5)
    hold = FPS // 3                                   # 3 fps, as in the source video
    for k in KITTI_FRAMES:
        w.put(compose(kitti[k], 'PART 1 · KITTI — NORMAL DRIVING', caption_for(KITTI_CAPTIONS, k), k, False), hold)

    w.card(chapter_card(crash_bg, 'Part 2', 'A real collision',
                        'Nexar dashcam dataset, clip 00046 — we run into the back of a minivan'), 3.5)
    for k in NEXAR_FRAMES:
        slow = k in SLOWMO
        args = (nexar[k], 'PART 2 · NEXAR CLIP 00046 — REAL COLLISION', caption_for(NEXAR_CAPTIONS, k), k, True)
        img = compose(*args, 'SLOW MOTION ½×' if slow else None)
        w.put(img, hold * (2 if slow else 1))
        if k == FREEZE_AT:
            frozen = compose(*args, 'PAUSED')
            vw = int(VID_H * NEXAR_SRC_ASPECT)
            x0 = (W - vw) // 2
            rounded_rect(frozen, (x0 + 8, 8), (x0 + vw - 8, VID_H - 8), RED, 10, 6)
            tag_w = 640
            cx, py = x0 + int(vw * 0.35), 470            # over the (blurred) hood, below the road scene
            rounded_rect(frozen, (cx - tag_w // 2, py), (cx + tag_w // 2, py + 80), RED, 16)
            draw_text(frozen, 'Warning 0.6 s before impact', (cx, py + 12), 40, TEXT, 'bold', 'ma')
            w.put(frozen, int(FREEZE_S * FPS))

    w.card(results_card(backdrop(kitti[200])), 9.0)
    w.card(credits_card(crash_bg), 7.0, 0.8)
    w.close()
    print(f'Saved {OUT} ({w.n / FPS:.0f} s)')


if __name__ == '__main__':
    main()
