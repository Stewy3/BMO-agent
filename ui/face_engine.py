"""Time-based robot expressions and a retained-mode Tk Canvas renderer."""

import math
import random
import tkinter as tk
from dataclasses import dataclass

from core.state import BotStates, FaceExpressions


@dataclass(frozen=True, slots=True)
class FacePose:
    eye_scale_x: float = 1.0
    eye_scale_y: float = 1.0
    gaze_x: float = 0.0
    gaze_y: float = 0.0
    blink_amount: float = 0.0
    mouth_openness: float = 0.0
    smile_amount: float = 0.65
    cheek_intensity: float = 0.0
    bob_offset: float = 0.0
    lean_scale: float = 1.0
    brow_tilt: float = 0.0
    hud_fraction: float = 0.0


_AUTO = {
    BotStates.WARMUP: FaceExpressions.SLEEPY,
    BotStates.IDLE: FaceExpressions.NEUTRAL,
    BotStates.LISTENING: FaceExpressions.CURIOUS,
    BotStates.FOLLOW_UP: FaceExpressions.CURIOUS,
    BotStates.THINKING: FaceExpressions.THOUGHTFUL,
    BotStates.SPEAKING: FaceExpressions.HAPPY,
    BotStates.CAPTURING: FaceExpressions.NEUTRAL,
    BotStates.ERROR: FaceExpressions.WORRIED,
}

_POSES = {
    FaceExpressions.NEUTRAL: FacePose(),
    FaceExpressions.HAPPY: FacePose(eye_scale_y=0.92, smile_amount=1, cheek_intensity=0.83),
    FaceExpressions.CURIOUS: FacePose(eye_scale_x=1.08, eye_scale_y=1.18, brow_tilt=0.9),
    FaceExpressions.EXCITED: FacePose(eye_scale_y=1.2, mouth_openness=0.68,
                                     smile_amount=1, cheek_intensity=1),
    FaceExpressions.THOUGHTFUL: FacePose(eye_scale_y=0.9, gaze_x=19, gaze_y=-15,
                                        mouth_openness=0.28, smile_amount=0.1, brow_tilt=1),
    FaceExpressions.WORRIED: FacePose(eye_scale_x=0.9, gaze_y=6, smile_amount=-1),
    FaceExpressions.SLEEPY: FacePose(eye_scale_y=0.42, gaze_y=9, smile_amount=0.35),
}


def _mix(a, b, weight):
    return a + (b - a) * weight


def _ease(t):
    return t * t * (3 - 2 * t)


class FaceAnimator:
    """Own visual timers only. No widgets, audio, or writes to shared state."""

    def __init__(self, rng=None):
        self.rng = rng if rng is not None else random.Random()
        self.reset()

    def reset(self):
        self.pose = FacePose(eye_scale_y=0.1)
        self._was_speaking = False
        self.elapsed = 0.0
        self.blink_start = self.rng.uniform(3, 6)
        self.next_glance = self.rng.uniform(1.8, 3.5)
        self.glance_end = 0.0
        self.glance = (0.0, 0.0)

    def _blink(self):
        age = self.elapsed - self.blink_start
        if age < 0:
            return 0.0
        if age < 0.065:
            return _ease(age / 0.065)
        if age < 0.100:
            return 1.0
        if age < 0.200:
            return 1 - _ease((age - 0.100) / 0.100)
        self.blink_start += self.rng.uniform(3, 6)
        return 0.0

    def _idle_gaze(self):
        if self.elapsed >= self.next_glance:
            self.glance = (self.rng.choice((-1, 1)) * self.rng.uniform(10, 20),
                           self.rng.uniform(-8, 8))
            self.glance_end = self.elapsed + self.rng.uniform(0.5, 1.1)
            self.next_glance = self.glance_end + self.rng.uniform(2, 4)
        return self.glance if self.elapsed < self.glance_end else (0.0, 0.0)

    def update(self, dt: float, state: str, expression: str, mouth_openness: float,
               *, hud_visible: bool = False) -> FacePose:
        dt = max(0.0, dt)
        self.elapsed += dt
        if expression == FaceExpressions.AUTO:
            expression = _AUTO.get(state, FaceExpressions.NEUTRAL)
        target = _POSES.get(expression, _POSES[FaceExpressions.NEUTRAL])
        gaze_x, gaze_y = target.gaze_x, target.gaze_y
        if state == BotStates.IDLE and expression == FaceExpressions.NEUTRAL:
            gaze_x, gaze_y = self._idle_gaze()

        lean = 1.0
        if state == BotStates.LISTENING:
            lean = 1.085
        elif state == BotStates.FOLLOW_UP:
            lean = 1.05
        elif state == BotStates.CAPTURING:
            lean = 1.025

        # Exponential smoothing keeps transition duration independent of frame rate.
        prev = self.pose
        weight = 1 - math.exp(-10.5 * dt)
        speaking = state == BotStates.SPEAKING
        if speaking:
            # The speech envelope already owns attack/release. Even an excited
            # expression must allow silence while waiting for the first PCM.
            opening = mouth_openness
        else:
            # Do not carry a vowel across an interrupt or into follow-up listening.
            resting = 0.0 if self._was_speaking else prev.mouth_openness
            opening = _mix(resting, target.mouth_openness, 1 - math.exp(-36 * dt))
        self._was_speaking = speaking
        self.pose = FacePose(
            eye_scale_x=_mix(prev.eye_scale_x, target.eye_scale_x, weight),
            eye_scale_y=_mix(prev.eye_scale_y, target.eye_scale_y, weight),
            gaze_x=_mix(prev.gaze_x, gaze_x, weight),
            gaze_y=_mix(prev.gaze_y, gaze_y, weight),
            blink_amount=self._blink(),
            mouth_openness=opening,
            smile_amount=_mix(prev.smile_amount, target.smile_amount, weight),
            cheek_intensity=_mix(prev.cheek_intensity, target.cheek_intensity, weight),
            bob_offset=3 * math.sin(self.elapsed * math.tau / 4.2),
            lean_scale=_mix(prev.lean_scale, lean, weight),
            brow_tilt=_mix(prev.brow_tilt, target.brow_tilt, weight),
            hud_fraction=_mix(prev.hud_fraction, float(hud_visible), weight),
        )
        return self.pose


# Openness, half width, upper and lower lip depth, vertical shift, smile curvature.
# Both contours share the same endpoints, including at the closed-curve pose.
_MOUTHS = (
    (0.00, 73, 0, 0, 0, 1.0),
    (0.10, 47, 3, 6, 1, 0.65),
    (0.28, 20, 19, 20, 1, 0.0),
    (0.60, 49, 26, 36, -4, 0.25),
    (1.00, 83, 8, 77, -29, 0.0),
)
_LIP_POINTS = tuple((-math.cos(i * math.pi / 16), math.sin(i * math.pi / 16))
                    for i in range(17))


def _mouth_shape(openness):
    for left, right in zip(_MOUTHS, _MOUTHS[1:]):
        if openness <= right[0]:
            weight = _ease((openness - left[0]) / (right[0] - left[0]))
            return tuple(_mix(a, b, weight) for a, b in zip(left[1:], right[1:]))
    return _MOUTHS[-1][1:]


class FaceEngine:
    """Draw a pose on Tk's main thread. Every canvas item is allocated once."""

    SCREEN = "#98D8C8"
    INK = "#14261E"
    BLUSH = "#F28B9C"

    def __init__(self, canvas: tk.Canvas, width: int = 800, height: int = 480):
        self.canvas = canvas
        self.width = width
        self.height = height
        self._coordinates = {}
        self._hidden = set()
        self._blush_intensity = None
        self._create_layers()

    def _create_layers(self):
        c = self.canvas
        c.configure(bg=self.SCREEN, highlightthickness=0, borderwidth=0)
        self.cheeks = [c.create_oval(0, 0, 0, 0, outline="") for _ in range(2)]
        self.eyes = [c.create_oval(0, 0, 0, 0, fill=self.INK, outline="") for _ in range(2)]
        self.glints = [c.create_oval(0, 0, 0, 0, fill=self.SCREEN, outline="") for _ in range(2)]
        self.brows = [c.create_line(0, 0, 0, 0, fill=self.INK, width=7,
                                    smooth=True, capstyle=tk.ROUND) for _ in range(2)]
        self.mouth = c.create_polygon(0, 0, 0, 0, 0, 0, fill=self.INK, outline=self.INK,
                                      width=9, smooth=True, joinstyle=tk.ROUND)
        self.teeth = c.create_polygon(0, 0, 0, 0, 0, 0, fill="#FFF7DF", outline="", smooth=True)
        self.tongue = c.create_polygon(0, 0, 0, 0, 0, 0, fill="#DB7486", outline="", smooth=True)

    def _place(self, item, *points):
        """Return whether this frame sent new coordinates to Tk."""
        if not points:
            if item not in self._hidden:
                self.canvas.itemconfigure(item, state=tk.HIDDEN)
                self._hidden.add(item)
            return False
        coords = tuple(round(v) for v in points)
        changed = self._coordinates.get(item) != coords
        if changed:
            self.canvas.coords(item, *coords)
            self._coordinates[item] = coords
        if item in self._hidden:
            self.canvas.itemconfigure(item, state=tk.NORMAL)
            self._hidden.remove(item)
        return changed

    def _draw_cheeks(self, pose):
        intensity = round(32 * pose.cheek_intensity) / 32
        if intensity != self._blush_intensity:
            channels = zip(bytes.fromhex(self.SCREEN[1:]), bytes.fromhex(self.BLUSH[1:]))
            color = "#" + "".join(f"{round(_mix(a, b, intensity)):02X}" for a, b in channels)
            for item in self.cheeks:
                self.canvas.itemconfigure(item, fill=color)
            self._blush_intensity = intensity
        s = self.scale
        for side, item in zip((-1, 1), self.cheeks):
            x, y = self.cx + side * 193 * s, self.cy + 12 * s
            self._place(item, x - 33 * s, y - 12 * s, x + 33 * s, y + 12 * s)

    def _draw_eyes(self, pose):
        s = self.scale
        rx = 24 * s * pose.eye_scale_x
        ry = s * _mix(38 * pose.eye_scale_y, 4, pose.blink_amount)
        worry = max(0, -pose.smile_amount)
        for i, side in enumerate((-1, 1)):
            x = self.cx + s * (side * 152 + pose.gaze_x)
            y = self.cy + s * (-47 + pose.gaze_y)
            self._place(self.eyes[i], x - rx, y - ry, x + rx, y + ry)
            if ry > 14 * s:
                gx, gy = x - rx * 0.22, y - ry * 0.46
                r = min(5 * s, ry * 0.18)
                self._place(self.glints[i], gx - r, gy - r, gx + r, gy + r)
            else:
                self._place(self.glints[i])
            by = y - s * (63 + 12 * side * pose.brow_tilt)
            tilt = s * (10 * worry * side - 5 * pose.brow_tilt)
            self._place(self.brows[i], x - 22 * s, by - tilt, x, by - 10 * s, x + 22 * s, by + tilt)

    def _draw_mouth(self, pose):
        s = self.scale
        width, upper, lower, offset, curve = _mouth_shape(pose.mouth_openness)
        top, bottom = [], []
        for u, arch in _LIP_POINTS:
            x = self.cx + s * width * u
            bend = curve * (32 * pose.smile_amount * (0.5 - u * u)
                            + 7 * max(0, -pose.smile_amount) * math.sin(2 * math.pi * u))
            y = self.cy + s * (51 + offset + bend)
            top.append((x, y - s * upper * arch))
            bottom.append((x, y + s * lower * arch))
        outline = top + bottom[-2:0:-1]
        changed = self._place(self.mouth, *(v for point in outline for v in point))

        # Grow the accents inside the contour, without a pop at the threshold.
        for item, threshold, edge, span, height in ((self.tongue, 0.52, bottom, 4, -27),
                                                   (self.teeth, 0.72, top, 3, 13)):
            if pose.mouth_openness <= threshold:
                self._place(item)
                continue
            amount = (pose.mouth_openness - threshold) / (1 - threshold)
            mid = len(edge) // 2
            lip = edge[mid - span:mid + span + 1]
            depth = height * amount * s
            inner = [(x, y + depth * (1 - ((j - span) / span) ** 2))
                     for j, (x, y) in enumerate(lip)]
            self._place(item, *(v for point in lip + inner[::-1] for v in point))
        return changed

    def render(self, pose: FacePose) -> bool:
        """Draw the pose and report a mouth geometry submission, not screen presentation."""
        # Make room for the transcript without moving or resizing any HUD widget.
        self.scale = min(self.width / 800, self.height / 480) * pose.lean_scale * (1 - 0.24 * pose.hud_fraction)
        self.cx = self.width * 0.5
        self.cy = self.height * (0.49 - 0.21 * pose.hud_fraction) + pose.bob_offset
        self._draw_cheeks(pose)
        self._draw_eyes(pose)
        return self._draw_mouth(pose)

    def reset(self) -> None:
        self.render(FacePose())
