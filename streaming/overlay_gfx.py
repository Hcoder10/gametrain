"""High-craft 1280x720 RGBA broadcast overlay renderer for Gameborn Live (Twitch / YouTube / X).

Layers (drawn in strict Z-order so the speech bubble always floats above obstructions):
  1. Existing authentic Minecraft 26.1.2 pixel-art HUD PNG (hotbar, overflow bag, craft/furnace popup).
  2. Top-left hook badge: pulsing LIVE pill + "AI HUMANOID BEATS MINECRAFT" (NO subtitle).
  3. Subagent-controlled action + live stats card right below the hook.
  4. Bottom-left checkpoint strip (Wood -> Stone -> Iron -> Bucket -> Nether -> End -> Dragon)
     with a 4x-supersampled mini cute Unitree G1 sprite bobbing right at the midpoint between
     the last passed checkpoint and the next target checkpoint (blinks periodically!).
  5. Dynamic 3D-projected Q&A speech bubble above G1's head, scaled smoothly by G1's apparent
     pixel height relative to the Minecraft spectator camera, viewport-clamped, and drawn LAST
     so it stays cleanly above any obstructing blocks or HUD panels.
"""
from __future__ import annotations

import io
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFilter, ImageFont

W, H = 1280, 720
FONTS_DIR = Path("C:/Windows/Fonts")

CHECKPOINTS: tuple[tuple[str, str], ...] = (
    ("wood", "Wood"),
    ("stone", "Stone"),
    ("iron", "Iron"),
    ("bucket", "Bucket"),
    ("nether", "Nether"),
    ("end", "End"),
    ("dragon", "Dragon"),
)


def _font(name: str, size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    p = FONTS_DIR / name
    if p.is_file():
        return ImageFont.truetype(str(p), size)
    for fb in ("segoeuib.ttf", "arialbd.ttf", "arial.ttf"):
        fp = FONTS_DIR / fb
        if fp.is_file():
            return ImageFont.truetype(str(fp), size)
    return ImageFont.load_default()


def _wrap_text(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.ImageFont, max_w: int, max_lines: int = 3) -> list[str]:
    words = " ".join(text.strip().split()).split(" ")
    if not words or words == [""]:
        return []
    lines: list[str] = []
    cur = ""
    overflow = False
    for idx, w in enumerate(words):
        cand = f"{cur} {w}".strip()
        if draw.textlength(cand, font=font) <= max_w or not cur:
            cur = cand
        else:
            if len(lines) + 1 >= max_lines:
                overflow = True
                break
            lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    if overflow and lines:
        last = lines[-1]
        while last and draw.textlength(last + "...", font=font) > max_w:
            last = last[:-1].rstrip()
        lines[-1] = (last + "...") if last else "..."
    return lines


def _draw_shadow_card(
    base: Image.Image,
    box: tuple[int, int, int, int],
    radius: int,
    fill: tuple[int, int, int, int],
    outline: tuple[int, int, int, int] = (255, 255, 255, 38),
    outline_w: int = 1,
    shadow_alpha: int = 120,
    shadow_offset: tuple[int, int] = (0, 5),
    shadow_blur: int = 10,
) -> None:
    x0, y0, x1, y1 = box
    pad = shadow_blur + 8
    sw = (x1 - x0) + 2 * pad
    sh = (y1 - y0) + 2 * pad
    sh_im = Image.new("RGBA", (sw, sh), (0, 0, 0, 0))
    sd = ImageDraw.Draw(sh_im)
    sd.rounded_rectangle(
        [pad + shadow_offset[0], pad + shadow_offset[1], pad + (x1 - x0) + shadow_offset[0], pad + (y1 - y0) + shadow_offset[1]],
        radius=radius,
        fill=(4, 7, 14, shadow_alpha),
    )
    sh_im = sh_im.filter(ImageFilter.GaussianBlur(shadow_blur))
    base.alpha_composite(sh_im, (x0 - pad, y0 - pad))
    dr = ImageDraw.Draw(base, "RGBA")
    dr.rounded_rectangle(box, radius=radius, fill=fill, outline=outline, width=outline_w)


def _make_cute_g1_sprite(phase: int = 0, blink: bool = False, crown: bool = False, height_px: int = 34) -> Image.Image:
    """Render an adorable 4x-supersampled chibi Unitree G1 humanoid sprite (transparent RGBA)."""
    S = 4
    cw, ch = 36 * S, 44 * S
    im = Image.new("RGBA", (cw, ch), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)

    cx = cw // 2
    white = (246, 249, 254, 255)
    shade = (205, 214, 228, 255)
    dark = (22, 28, 40, 255)
    joint = (72, 84, 104, 255)
    outline = (15, 20, 30, 235)
    eye = (56, 216, 255, 255)
    eye_hi = (230, 252, 255, 255)
    ow = 2 * S

    # Slight alternating cute stride
    l_leg_dy = -2 * S if phase == 0 else 2 * S
    r_leg_dy = 2 * S if phase == 0 else -2 * S
    l_arm_dy = 2 * S if phase == 0 else -2 * S
    r_arm_dy = -2 * S if phase == 0 else 2 * S

    # Tiny contact shadow at feet
    d.ellipse([cx - 8 * S, 39 * S, cx + 8 * S, 42.5 * S], fill=(0, 0, 0, 95))

    # Legs (stubby glossy white + dark knee/foot)
    for sx, ldy in ((-4.2, l_leg_dy), (4.2, r_leg_dy)):
        lx = int(cx + sx * S)
        top_y = int(31 * S + ldy * 0.4)
        bot_y = int(40 * S + ldy * 0.6)
        d.rounded_rectangle([lx - 2.6 * S, top_y, lx + 2.6 * S, bot_y], radius=2.2 * S, fill=white, outline=outline, width=int(1.6 * S))
        d.rectangle([lx - 2.0 * S, bot_y - 2.6 * S, lx + 2.0 * S, bot_y - 0.6 * S], fill=dark)

    # Arms (tiny rounded arms swinging gently)
    for sx, ady in ((-9.2, l_arm_dy), (9.2, r_arm_dy)):
        ax = int(cx + sx * S)
        top_y = int(22.5 * S + ady * 0.4)
        bot_y = int(31.5 * S + ady * 0.6)
        d.rounded_rectangle([ax - 2.2 * S, top_y, ax + 2.2 * S, bot_y], radius=2.0 * S, fill=white, outline=outline, width=int(1.5 * S))
        d.ellipse([ax - 1.9 * S, bot_y - 2.6 * S, ax + 1.9 * S, bot_y + 0.6 * S], fill=joint)

    # Torso (rounded sleek white chest + dark waist/chest accent)
    d.rounded_rectangle([cx - 7.4 * S, 21.5 * S, cx + 7.4 * S, 32.8 * S], radius=4.2 * S, fill=white, outline=outline, width=ow)
    d.rounded_rectangle([cx - 4.8 * S, 29.0 * S, cx + 4.8 * S, 32.4 * S], radius=1.8 * S, fill=joint)
    d.rounded_rectangle([cx - 4.2 * S, 24.0 * S, cx + 4.2 * S, 27.6 * S], radius=1.6 * S, fill=shade)
    # Glowing tiny chest LED
    d.ellipse([cx - 1.2 * S, 24.7 * S, cx + 1.2 * S, 27.1 * S], fill=eye)

    # Neck
    d.rectangle([cx - 2.4 * S, 19.6 * S, cx + 2.4 * S, 22.0 * S], fill=joint)

    # Chibi Head (oversized rounded Unitree G1 egg-helmet)
    d.rounded_rectangle([cx - 10.2 * S, 7.2 * S, cx + 10.2 * S, 20.6 * S], radius=6.8 * S, fill=white, outline=outline, width=ow)
    # Little side ear-pods
    d.rounded_rectangle([cx - 11.4 * S, 11.5 * S, cx - 9.2 * S, 16.5 * S], radius=1.1 * S, fill=joint, outline=outline, width=S)
    d.rounded_rectangle([cx + 9.2 * S, 11.5 * S, cx + 11.4 * S, 16.5 * S], radius=1.1 * S, fill=joint, outline=outline, width=S)
    # Dark glossy visor mask
    d.rounded_rectangle([cx - 7.8 * S, 10.2 * S, cx + 7.8 * S, 17.8 * S], radius=3.8 * S, fill=dark)

    # Expressive glowing cyan eyes
    if blink:
        for ex in (cx - 3.3 * S, cx + 3.3 * S):
            d.rounded_rectangle([ex - 1.8 * S, 13.5 * S, ex + 1.8 * S, 14.9 * S], radius=0.7 * S, fill=eye)
    else:
        for ex in (cx - 3.3 * S, cx + 3.3 * S):
            d.ellipse([ex - 1.9 * S, 12.1 * S, ex + 1.9 * S, 16.0 * S], fill=eye)
            d.ellipse([ex - 0.9 * S, 12.6 * S, ex + 0.5 * S, 14.0 * S], fill=eye_hi)

    # Subtle top-helmet gloss highlight
    d.rounded_rectangle([cx - 5.2 * S, 8.2 * S, cx + 2.5 * S, 9.4 * S], radius=0.6 * S, fill=(255, 255, 255, 210))

    if crown:
        gold = (250, 204, 21, 255)
        pts = [(cx - 5.5 * S, 7.6 * S), (cx - 6.5 * S, 2.5 * S), (cx - 2.2 * S, 5.2 * S),
               (cx, 1.5 * S), (cx + 2.2 * S, 5.2 * S), (cx + 6.5 * S, 2.5 * S), (cx + 5.5 * S, 7.6 * S)]
        d.polygon(pts, fill=gold, outline=outline)

    tw = int(round(height_px * cw / ch))
    return im.resize((tw, height_px), Image.Resampling.LANCZOS)


def project_mc_point(
    pt: tuple[float, float, float],
    eye: tuple[float, float, float],
    yaw_deg: float,
    pitch_deg: float,
    vfov_deg: float = 80.0,
    width: int = W,
    height: int = H,
) -> tuple[float, float, float] | None:
    """Project a Minecraft world point (x, y, z) to screen pixel `(u, v, depth)`.

    Returns None only if behind the camera near plane (`depth <= 0.15`).
    """
    yr = math.radians(yaw_deg)
    pr = math.radians(pitch_deg)
    cp, sp = math.cos(pr), math.sin(pr)
    sy, cy = math.sin(yr), math.cos(yr)

    # Minecraft camera basis: yaw=0 -> +Z (south), yaw=90 -> -X (west), pitch>0 -> looking down (-Y)
    fx, fy_v, fz = -sy * cp, -sp, cy * cp
    rx, ry_v, rz = -cy, 0.0, -sy
    # U = cross(R, F)
    ux = ry_v * fz - rz * fy_v
    uy = rz * fx - rx * fz
    uz = rx * fy_v - ry_v * fx

    dx, dy, dz = pt[0] - eye[0], pt[1] - eye[1], pt[2] - eye[2]
    depth = dx * fx + dy * fy_v + dz * fz
    if depth <= 0.15:
        return None
    right = dx * rx + dy * ry_v + dz * rz
    up = dx * ux + dy * uy + dz * uz

    focal = (height * 0.5) / math.tan(math.radians(vfov_deg) * 0.5)
    u = (width * 0.5) + (right / depth) * focal
    v = (height * 0.5) - (up / depth) * focal
    return (u, v, depth)


@dataclass
class SpeechBubble:
    user: str
    question: str
    reply: str
    start_ts: float
    end_ts: float
    votes: int = 1


def _fmt_elapsed(seconds: float) -> str:
    s = max(0, int(seconds))
    h, rem = divmod(s, 3600)
    m, sec = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{sec:02d}"


def _auto_status_line(telem: dict[str, Any]) -> str:
    if not telem.get("ok"):
        return "Connecting to Unitree G1..."
    if not telem.get("upright", True):
        return "Getting back upright..."
    aj = telem.get("active_job") or {}
    nm = str(aj.get("name") or "")
    ht = str(aj.get("hud_text") or "")
    if nm == "dig_staircase":
        return "Digging down for iron..."
    if nm == "dig_staircase_up":
        return "Digging staircase back up..."
    if nm == "mine_at":
        return "Mining target block..."
    if nm == "place_block":
        return "Placing block..."
    if nm == "walk_to":
        return "Walking to next waypoint..."
    if nm == "explore":
        return "Exploring for caves & ore..."
    if nm == "craft_item":
        return "Crafting new gear..."
    if nm == "smelt_item":
        return "Smelting iron ore..."
    if nm == "use_bucket":
        return "Scooping with bucket..."
    if nm == "bridge_gap":
        return "Bridging over gap..."
    if nm == "cast_obsidian":
        return "Casting Nether portal obsidian..."
    if nm == "ignite_portal":
        return "Lighting the Nether portal!"
    if nm == "fight_mob":
        return "Fighting a mob!"
    if ht:
        return ht.split("(")[0].replace("_", " ").strip().capitalize()[:48]
    return "Planning next move..."


def _highest_checkpoint(telem: dict[str, Any]) -> int:
    """Return index of highest passed checkpoint (-1 if none yet, 0..6 for Wood..Dragon)."""
    ms = telem.get("milestones") or {}
    passed = [
        bool(ms.get("wood_chopped")),
        bool(ms.get("stone_mined") or int(telem.get("pick_tier", 0)) >= 2),
        bool(ms.get("iron_smelted") or telem.get("iron_smelted") or int(telem.get("iron", 0)) >= 1 or int(telem.get("bucket", 0)) >= 1),
        bool(int(telem.get("bucket", 0)) >= 1),
        bool(ms.get("nether_entered") or telem.get("nether")),
        bool(ms.get("end_entered")),
        bool(ms.get("dragon_slain")),
    ]
    k = -1
    for i, ok in enumerate(passed):
        if ok:
            k = i
    return k


class BroadcastOverlayRenderer:
    def __init__(self) -> None:
        self.f_live = _font("seguibl.ttf", 14)
        self.f_hook = _font("seguibl.ttf", 32)
        self.f_note = _font("segoeuib.ttf", 16)
        self.f_stat = _font("consolab.ttf", 13)
        self.f_cta = _font("segoeuib.ttf", 12)
        self.f_cp = _font("segoeuib.ttf", 11)
        self.f_cp_title = _font("seguibl.ttf", 10)

        # Pre-render 4x supersampled mini cute G1 sprites (crisp 40px)
        self.g1_sprites = {
            (0, False, False): _make_cute_g1_sprite(0, False, False, 40),
            (1, False, False): _make_cute_g1_sprite(1, False, False, 40),
            (0, True, False): _make_cute_g1_sprite(0, True, False, 40),
            (1, True, False): _make_cute_g1_sprite(1, True, False, 40),
            (0, False, True): _make_cute_g1_sprite(0, False, True, 42),
            (1, False, True): _make_cute_g1_sprite(1, False, True, 42),
        }

        # Pre-render crisp 4x checkmark icon (12x12)
        self._chk = self._make_check_icon(14)

        # Smoothed screen anchor for speech bubble
        self._sm_u: float = 640.0
        self._sm_v: float = 280.0
        self._sm_scale: float = 0.95
        self._sm_valid: bool = False

        # Pre-bake static top-left hook background for speed
        self._hook_text = "AI HUMANOID BEATS MINECRAFT"
        self._t0 = time.monotonic()

    @staticmethod
    def _make_check_icon(size: int) -> Image.Image:
        S = 4
        im = Image.new("RGBA", (size * S, size * S), (0, 0, 0, 0))
        d = ImageDraw.Draw(im)
        r = size * S - 2
        d.ellipse([1, 1, r, r], fill=(16, 185, 129, 255), outline=(167, 243, 208, 220), width=S)
        d.line(
            [(size * S * 0.27, size * S * 0.52), (size * S * 0.44, size * S * 0.69), (size * S * 0.74, size * S * 0.34)],
            fill=(255, 255, 255, 255),
            width=int(1.9 * S),
            joint="curve",
        )
        return im.resize((size, size), Image.Resampling.LANCZOS)

    def _draw_hook(self, canvas: Image.Image, t: float) -> tuple[int, int]:
        # Top-CENTER bold hook (32px) so Twitch's top-left LIVE badge on 318px browse cards
        # NEVER covers our title, and it remains crisp & readable at 1/4 thumbnail scale!
        dr = ImageDraw.Draw(canvas, "RGBA")
        hw = int(dr.textlength(self._hook_text, font=self.f_hook))
        dot_space = 24
        pad_x = 18
        box_w = pad_x + dot_space + hw + pad_x
        box_h = 52
        x0 = (W - box_w) // 2
        y0 = 12
        _draw_shadow_card(
            canvas,
            (x0, y0, x0 + box_w, y0 + box_h),
            radius=14,
            fill=(10, 13, 22, 222),
            outline=(255, 255, 255, 62),
            outline_w=2,
            shadow_alpha=165,
        )
        dr = ImageDraw.Draw(canvas, "RGBA")
        # Pulsing live red dot (no duplicate LIVE text box — Twitch renders its own badge)
        pulse = 0.5 + 0.5 * math.sin(t * 4.2)
        dcx, dcy = x0 + pad_x + 6, y0 + box_h // 2
        dr.ellipse([dcx - 9, dcy - 9, dcx + 9, dcy + 9], fill=(239, 68, 68, int(45 + 65 * pulse)))
        dr.ellipse([dcx - 5.5, dcy - 5.5, dcx + 5.5, dcy + 5.5], fill=(239, 68, 68, 255))
        # Bold hook text (NO subtitle!)
        tx = x0 + pad_x + dot_space
        ty = y0 + 5
        dr.text((tx + 2, ty + 2), self._hook_text, font=self.f_hook, fill=(0, 0, 0, 195))
        dr.text((tx, ty), self._hook_text, font=self.f_hook, fill=(252, 253, 255, 255))
        return x0 + box_w, y0 + box_h

    def _draw_action_card(
        self,
        canvas: Image.Image,
        telem: dict[str, Any],
        custom_note: str | None,
        t: float,
    ) -> int:
        note = (custom_note or "").strip() or _auto_status_line(telem)
        upright = bool(telem.get("upright", True))
        dim = str(telem.get("dim", "overworld"))
        if not upright:
            accent = (245, 158, 11, 255)   # amber
        elif "nether" in dim:
            accent = (244, 63, 94, 255)    # crimson
        elif "end" in dim:
            accent = (168, 85, 247, 255)   # violet
        elif custom_note:
            accent = (56, 189, 248, 255)   # sky cyan
        else:
            accent = (52, 211, 153, 255)   # emerald

        x0, y0, card_w = 18, 70, 356
        tmp_dr = ImageDraw.Draw(canvas, "RGBA")
        lines = _wrap_text(tmp_dr, note, self.f_note, card_w - 38, max_lines=2) or ["Standing by..."]
        line_h = 20
        text_h = len(lines) * line_h
        card_h = 12 + text_h + 10 + 1 + 8 + 16 + 10

        _draw_shadow_card(
            canvas,
            (x0, y0, x0 + card_w, y0 + card_h),
            radius=13,
            fill=(10, 13, 22, 194),
            outline=(255, 255, 255, 40),
            outline_w=1,
            shadow_alpha=125,
        )
        dr = ImageDraw.Draw(canvas, "RGBA")
        # Crisp colored left accent pill
        dr.rounded_rectangle([x0 + 9, y0 + 11, x0 + 13, y0 + card_h - 11], radius=2, fill=accent)

        # Subagent status line(s)
        ty = y0 + 10
        for ln in lines:
            dr.text((x0 + 23, ty + 1), ln, font=self.f_note, fill=(0, 0, 0, 140))
            dr.text((x0 + 22, ty), ln, font=self.f_note, fill=(241, 245, 249, 255))
            ty += line_h

        # Subtle divider
        dy = y0 + 12 + text_h + 6
        dr.line([(x0 + 22, dy), (x0 + card_w - 14, dy)], fill=(255, 255, 255, 28), width=1)

        # Compact stats strip
        up_pct = float(telem.get("uptime_pct", 100.0))
        falls = int(telem.get("falls", 0))
        yv = int(telem.get("y", 64))
        elapsed = float(telem.get("total_steps", 0)) / 50.0
        sy = dy + 8
        sx = x0 + 22
        parts = [
            (f"UP {up_pct:.1f}%", (110, 231, 183, 255) if upright else (253, 186, 116, 255)),
            (" · ", (100, 116, 139, 220)),
            (f"FALLS {falls}", (203, 213, 225, 255)),
            (" · ", (100, 116, 139, 220)),
            (f"Y {yv}", (147, 197, 253, 255)),
            (" · ", (100, 116, 139, 220)),
            (_fmt_elapsed(elapsed), (226, 232, 240, 235)),
        ]
        for seg, col in parts:
            dr.text((sx, sy), seg, font=self.f_stat, fill=col)
            sx += int(dr.textlength(seg, font=self.f_stat))
        return y0 + card_h

    def _draw_chat_cta(self, canvas: Image.Image, top_y: int, t: float) -> None:
        """Subtle interactive chat prompt below the action card (never under the hook, clear of HUD)."""
        label = "Ask me anything in chat — I reply live!"
        tmp = ImageDraw.Draw(canvas, "RGBA")
        tw = int(tmp.textlength(label, font=self.f_cta))
        x0, y0 = 18, top_y + 7
        w = 12 + 16 + 7 + tw + 13
        h = 26
        pulse = 0.5 + 0.5 * math.sin(t * 2.2)
        outline = (167, 139, 250, int(95 + 65 * pulse))
        _draw_shadow_card(
            canvas,
            (x0, y0, x0 + w, y0 + h),
            radius=13,
            fill=(18, 14, 34, 198),
            outline=outline,
            outline_w=1,
            shadow_alpha=105,
            shadow_offset=(0, 3),
            shadow_blur=7,
        )
        dr = ImageDraw.Draw(canvas, "RGBA")
        # Crisp vector speech-bubble icon (Twitch purple)
        ix, iy = x0 + 11, y0 + 7
        pcol = (168, 85, 247, 255)
        dr.rounded_rectangle([ix, iy, ix + 13, iy + 10], radius=3, fill=pcol)
        dr.polygon([(ix + 3, iy + 9), (ix + 7, iy + 9), (ix + 2, iy + 13)], fill=pcol)
        for dx in (3.5, 6.5, 9.5):
            dr.ellipse([ix + dx - 1, iy + 4, ix + dx + 1, iy + 6], fill=(255, 255, 255, 240))
        dr.text((ix + 20, y0 + 5), label, font=self.f_cta, fill=(237, 233, 254, 248))

    def _draw_checkpoints(self, canvas: Image.Image, telem: dict[str, Any], t: float) -> None:
        # Positioned flush with bottom of centered MC hotbar (y=712), clean gutter before x ~= 367
        x0, y0, card_w, card_h = 14, 632, 342, 80
        _draw_shadow_card(
            canvas,
            (x0, y0, x0 + card_w, y0 + card_h),
            radius=14,
            fill=(10, 13, 22, 200),
            outline=(255, 255, 255, 42),
            outline_w=1,
            shadow_alpha=135,
        )
        dr = ImageDraw.Draw(canvas, "RGBA")
        n = len(CHECKPOINTS)
        pad_l, pad_r = 25, 25
        span = card_w - pad_l - pad_r
        xs = [x0 + pad_l + (span * i) / (n - 1) for i in range(n)]
        track_y = y0 + 50

        k = _highest_checkpoint(telem)  # -1..6
        # Compute mini G1 X position: strictly halfway between passed checkpoint k and next k+1!
        if k < 0:
            g1_x = xs[0] - 11.0
        elif k >= n - 1:
            g1_x = xs[-1]
        else:
            g1_x = 0.5 * (xs[k] + xs[k + 1])

        # Base unreached track
        dr.rounded_rectangle([xs[0], track_y - 2.5, xs[-1], track_y + 2.5], radius=2.5, fill=(51, 65, 85, 220))
        # Passed track + glowing progress lead up to G1's midpoint
        if k >= 0:
            end_x = g1_x if k < n - 1 else xs[-1]
            dr.rounded_rectangle([xs[0], track_y - 2.5, end_x, track_y + 2.5], radius=2.5, fill=(16, 185, 129, 255))

        pulse = 0.5 + 0.5 * math.sin(t * 4.0)
        for i, (_, label) in enumerate(CHECKPOINTS):
            nx = xs[i]
            if i <= k:
                # Passed node with crisp supersampled checkmark
                canvas.alpha_composite(self._chk, (int(nx - 7), int(track_y - 7)))
                dr = ImageDraw.Draw(canvas, "RGBA")
                lcol = (167, 243, 208, 255)
            elif i == k + 1:
                # Next active target node (pulsing amber ring)
                gr = 8 + 2.5 * pulse
                dr.ellipse([nx - gr, track_y - gr, nx + gr, track_y + gr], fill=(251, 191, 36, int(45 + 55 * pulse)))
                dr.ellipse([nx - 6, track_y - 6, nx + 6, track_y + 6], fill=(15, 23, 42, 255), outline=(251, 191, 36, 255), width=2)
                dr.ellipse([nx - 2.2, track_y - 2.2, nx + 2.2, track_y + 2.2], fill=(253, 224, 71, 255))
                lcol = (254, 240, 138, 255)
            else:
                # Future node
                dr.ellipse([nx - 4.5, track_y - 4.5, nx + 4.5, track_y + 4.5], fill=(30, 41, 59, 255), outline=(120, 136, 159, 235), width=1)
                lcol = (178, 192, 212, 232)

            lw = dr.textlength(label, font=self.f_cp)
            dr.text((nx - lw * 0.5, track_y + 12), label, font=self.f_cp, fill=lcol)

        # Mini cute Unitree G1 standing right on the track between k and k+1!
        phase = 0 if (int(t * 4.5) % 2 == 0) else 1
        blink = ((t % 3.6) > 3.44) and (k < n - 1)
        crowned = k >= n - 1
        sp = self.g1_sprites[(phase, blink, crowned)]
        bob = -abs(math.sin(t * 4.5)) * (3.2 if telem.get("upright", True) else 1.0)
        gx = int(round(g1_x - sp.width * 0.5))
        gy = int(round(track_y - sp.height - 2 + bob))
        canvas.alpha_composite(sp, (gx, gy))

    def _update_g1_anchor(self, cam: dict[str, Any] | None) -> bool:
        if not cam or not cam.get("ok") or not cam.get("robot_pos"):
            return self._sm_valid
        eye = tuple(float(v) for v in cam["eye"])
        rp = tuple(float(v) for v in cam["robot_pos"])
        yaw = float(cam["yaw_deg"])
        pitch = float(cam["pitch_deg"])
        vfov = float(cam.get("vfov_deg", 80.0))
        upright = bool(cam.get("upright", True))

        head_off = 1.85 if upright else 0.78
        p_head = project_mc_point((rp[0], rp[1] + head_off, rp[2]), eye, yaw, pitch, vfov)
        p_feet = project_mc_point((rp[0], rp[1], rp[2]), eye, yaw, pitch, vfov)
        if p_head is None:
            return self._sm_valid
        uh, vh, depth = p_head
        if p_feet is not None:
            px_h = abs(p_feet[1] - vh)
        else:
            px_h = (head_off / max(0.5, depth)) * (H * 0.5 / math.tan(math.radians(vfov) * 0.5))
        # Scale smoothly with G1's apparent pixel height relative to camera
        scale = max(0.78, min(1.30, px_h / (170.0 if upright else 92.0)))
        if not self._sm_valid:
            self._sm_u, self._sm_v, self._sm_scale = uh, vh, scale
            self._sm_valid = True
        else:
            a = 0.42
            self._sm_u += a * (uh - self._sm_u)
            self._sm_v += a * (vh - self._sm_v)
            self._sm_scale += 0.30 * (scale - self._sm_scale)
        return True

    def _draw_speech_bubble(
        self,
        canvas: Image.Image,
        bubble: SpeechBubble | None,
        now: float,
    ) -> None:
        if bubble is None or now < bubble.start_ts or now > bubble.end_ts:
            return
        # Smooth fade-in (0.18s) and fade-out (0.32s)
        age = now - bubble.start_ts
        rem = bubble.end_ts - now
        alpha = min(1.0, age / 0.18, rem / 0.32)
        if alpha <= 0.02:
            return

        sc = self._sm_scale
        f_usr = _font("seguibl.ttf", max(10, int(round(12 * sc))))
        f_q = _font("segoeuib.ttf", max(10, int(round(12 * sc))))
        f_rep = _font("segoeuib.ttf", max(13, int(round(16 * sc))))

        pad_x = int(round(16 * sc))
        pad_y = int(round(12 * sc))
        max_bw = int(round(360 * sc))
        min_bw = int(round(200 * sc))
        inner_max = max_bw - 2 * pad_x

        tmp = Image.new("RGBA", (10, 10), (0, 0, 0, 0))
        td = ImageDraw.Draw(tmp)

        is_self = bubble.user.upper() in ("G1", "G1 LIVE")
        is_mile = bubble.user.upper() == "MILESTONE"
        if is_mile:
            user_tag = "MILESTONE!"
            pill_rgb = (16, 185, 129)
        elif is_self:
            user_tag = "G1 LIVE"
            pill_rgb = (14, 165, 233)
        else:
            user_tag = f"@{bubble.user[:18]}"
            if bubble.votes > 1:
                user_tag += f" x{bubble.votes}"
            pill_rgb = (145, 70, 255)
        q_clean = f"\"{bubble.question.strip()}\"" if bubble.question.strip() else ""
        q_lines = _wrap_text(td, q_clean, f_q, inner_max, max_lines=2) if q_clean else []
        r_lines = _wrap_text(td, bubble.reply, f_rep, inner_max, max_lines=4)

        q_lh = max(13, int(round(15 * sc)))
        r_lh = max(16, int(round(20 * sc)))
        ut_w = int(td.textlength(user_tag, font=f_usr)) + int(round(14 * sc))
        ut_h = max(16, int(round(19 * sc)))
        max_line_w = max(
            [ut_w]
            + [int(td.textlength(l, font=f_q)) for l in q_lines]
            + [int(td.textlength(l, font=f_rep)) for l in r_lines]
        )
        bw = max(min_bw, min(max_bw, max_line_w + 2 * pad_x))
        hdr_h = ut_h + (int(round(4 * sc)) + len(q_lines) * q_lh if q_lines else 0)
        div_gap = int(round(12 * sc)) if q_lines or user_tag else 0
        bh = pad_y + hdr_h + div_gap + len(r_lines) * r_lh + pad_y
        tail_h = int(round(15 * sc))
        tail_w = int(round(16 * sc))

        # Anchor above G1's projected head, clamped inside safe viewport & clear of top-left cards
        ax = self._sm_u if self._sm_valid else 640.0
        ay = self._sm_v if self._sm_valid else 300.0
        bx = int(round(ax - bw * 0.5))
        by = int(round(ay - bh - tail_h - int(round(10 * sc))))

        # Keep comfortably inside screen bounds (below top-center hook y=64, above hotbar!)
        bx = max(20, min(W - bw - 20, bx))
        by = max(76, min(H - bh - tail_h - 96, by))
        # Avoid overlapping top-left hook+stats+CTA block [14..374, 14..198]
        if bx < 374 and by < 198:
            if ax > 280 or (W - 384 - 20) >= bw:
                bx = min(W - bw - 20, 380)

        # Render bubble on an isolated layer so alpha fades smoothly
        pad = 18
        lw, lh = bw + 2 * pad, bh + tail_h + 2 * pad
        layer = Image.new("RGBA", (lw, lh), (0, 0, 0, 0))
        rad = int(round(16 * sc))
        ow = max(2, int(round(2.4 * sc)))
        bg_col = (250, 252, 255, int(248 * alpha))
        border_col = (15, 23, 42, int(240 * alpha))

        # Soft drop shadow
        sh = Image.new("RGBA", (lw, lh), (0, 0, 0, 0))
        sd = ImageDraw.Draw(sh)
        sd.rounded_rectangle([pad, pad + 5, pad + bw, pad + bh + 5], radius=rad, fill=(4, 8, 18, int(135 * alpha)))
        sh = sh.filter(ImageFilter.GaussianBlur(8))
        layer.alpha_composite(sh, (0, 0))

        ld = ImageDraw.Draw(layer, "RGBA")
        # Pointer tail aimed toward G1's head (clamped along bottom edge of bubble)
        tip_x = max(pad + rad + 6, min(pad + bw - rad - 6, int(round(ax - bx)) + pad))
        tip_y = pad + bh + tail_h
        base_l = max(pad + rad, tip_x - tail_w // 2)
        base_r = min(pad + bw - rad, tip_x + tail_w // 2)
        ld.polygon([(base_l, pad + bh - 2), (base_r, pad + bh - 2), (tip_x, tip_y)], fill=bg_col, outline=border_col)

        # Main rounded bubble
        ld.rounded_rectangle([pad, pad, pad + bw, pad + bh], radius=rad, fill=bg_col, outline=border_col, width=ow)
        # Seam-hide over tail base
        ld.line([(base_l + ow, pad + bh), (base_r - ow, pad + bh)], fill=bg_col, width=ow + 3)

        # Viewer / G1 / Milestone pill
        cy = pad + pad_y
        ld.rounded_rectangle(
            [pad + pad_x, cy, pad + pad_x + ut_w, cy + ut_h],
            radius=max(6, int(round(8 * sc))),
            fill=(pill_rgb[0], pill_rgb[1], pill_rgb[2], int(245 * alpha)),
        )
        ld.text((pad + pad_x + int(round(7 * sc)), cy + max(1, int(round(2 * sc)))), user_tag, font=f_usr, fill=(255, 255, 255, int(255 * alpha)))
        cy += ut_h + int(round(4 * sc))

        for ql in q_lines:
            ld.text((pad + pad_x, cy), ql, font=f_q, fill=(71, 85, 105, int(235 * alpha)))
            cy += q_lh

        if q_lines or user_tag:
            cy += int(round(5 * sc))
            ld.line([(pad + pad_x, cy), (pad + bw - pad_x, cy)], fill=(203, 213, 225, int(200 * alpha)), width=1)
            cy += int(round(7 * sc))

        for rl in r_lines:
            ld.text((pad + pad_x, cy), rl, font=f_rep, fill=(15, 23, 42, int(255 * alpha)))
            cy += r_lh

        canvas.alpha_composite(layer, (bx - pad, by - pad))

    def render(
        self,
        telem: dict[str, Any],
        cam: dict[str, Any] | None,
        hud_img: Image.Image | None,
        custom_note: str | None,
        bubble: SpeechBubble | None,
        now: float | None = None,
    ) -> Image.Image:
        t = time.monotonic() - self._t0
        ts = now if now is not None else time.time()
        canvas = Image.new("RGBA", (W, H), (0, 0, 0, 0))

        # 1. Existing Minecraft 26.1.2 pixel-art HUD (hotbar, overflow, crafting/furnace popup)
        if hud_img is not None:
            canvas.alpha_composite(hud_img, (0, 0))

        # 2. Top-left LIVE hook (NO subtitle)
        self._draw_hook(canvas, t)

        # 3. Subagent action + stats card + subtle interactive chat CTA
        card_bot = self._draw_action_card(canvas, telem, custom_note, t)
        self._draw_chat_cta(canvas, card_bot, t)

        # 4. Bottom-left checkpoint strip + mini cute G1
        self._draw_checkpoints(canvas, telem, t)

        # 5. Update 3D-projected G1 anchor & draw speech bubble LAST (above everything!)
        self._update_g1_anchor(cam)
        self._draw_speech_bubble(canvas, bubble, ts)
        return canvas
