#!/usr/bin/env python3
"""
Gametrain Automated Viral Auto-Clipper (9:16 TikTok / YouTube Shorts / Reels)

- Zero-overhead live rolling buffer: records 3s MPEG-TS copy segments from
  http://127.0.0.1:8098/stream.ts (720p30 video + live G1 TTS voice + BGM).
- Watches live telemetry (cube:8097/telemetry) and relay status (127.0.0.1:8098/status)
  for viral moments:
    1. milestone_unlock     (Obsidian cast, Nether entry, Fortress, End, Dragon)
    2. chat_qa_roast        (Viewer asks live chat question -> G1 answers with TTS)
    3. epic_getup_recovery  (Long fall -> real-physics ANY-Stuck recovery)
    4. nether_or_climb      (Nether action, prone ceiling break, big vertical climb)
    5. periodic_highlight   (Clean active gameplay clip every 20m, or --clip-now)
- Auto-renders crisp 1080x1920 9:16 vertical Shorts with bold hook header,
  clean zoomed hero Minecraft frame + 2x robot-joints cam, live TTS audio, and
  CTA pill straight into ~/Downloads/Gametrain_Viral_Clips/.
"""
from __future__ import annotations

import argparse
import collections
import datetime
import json
import os
import queue
import re
import shutil
import subprocess
import tempfile
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont

OUT_DIR = Path.home() / "Downloads" / "Gametrain_Viral_Clips"
RING_DIR = Path(tempfile.gettempdir()) / "gametrain_clip_ring"
RELAY_STATUS_URL = os.environ.get("RELAY_STATUS_URL", "http://127.0.0.1:8098/status")
RELAY_STREAM_URL = os.environ.get("RELAY_STREAM_URL", "http://127.0.0.1:8098/stream.ts")
TELEM_URL = os.environ.get("TELEMETRY_URL", "http://127.0.0.1:8097/telemetry")

CW, CH = 1080, 1920
SEG_SECS = 3
SEG_WRAP = 16  # ~48s rolling buffer


def log(msg: str) -> None:
    ts = datetime.datetime.now().strftime("%H:%M:%S")
    print(f"[{ts}] [auto-clipper] {msg}", flush=True)


def _fetch_json(url: str, timeout: float = 4.0) -> dict[str, Any]:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r:
            return json.loads(r.read().decode("utf-8", errors="replace"))
    except Exception:
        return {}


def _load_font(size: int, bold: bool = True) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    cands = (
        [
            r"C:\Windows\Fonts\segoeuib.ttf",
            r"C:\Windows\Fonts\arialbd.ttf",
            r"C:\Windows\Fonts\impact.ttf",
        ]
        if bold
        else [
            r"C:\Windows\Fonts\segoeui.ttf",
            r"C:\Windows\Fonts\arial.ttf",
        ]
    )
    for fp in cands:
        if os.path.isfile(fp):
            try:
                return ImageFont.truetype(fp, size)
            except Exception:
                pass
    return ImageFont.load_default()


def _wrap_lines(draw: ImageDraw.ImageDraw, text: str, font: Any, max_w: int) -> list[str]:
    words = text.strip().split()
    if not words:
        return []
    lines: list[str] = []
    cur = words[0]
    for w in words[1:]:
        test = cur + " " + w
        bb = draw.textbbox((0, 0), test, font=font)
        if (bb[2] - bb[0]) <= max_w:
            cur = test
        else:
            lines.append(cur)
            cur = w
    lines.append(cur)
    return lines[:3]


def build_overlay_png(
    out_png: Path,
    headline: str,
    subline: str,
    badge_text: str,
    accent_rgb: tuple[int, int, int] = (255, 196, 36),
) -> None:
    """Create crisp 1080x1920 RGBA Shorts/TikTok frame (transparent gameplay cutouts)."""
    im = Image.new("RGBA", (CW, CH), (0, 0, 0, 0))
    dr = ImageDraw.Draw(im)

    # Top opaque backdrop (y = 0..340)
    dr.rectangle([0, 0, CW, 340], fill=(10, 12, 20, 248))
    # Subtle top accent bar
    dr.rectangle([0, 0, CW, 10], fill=(*accent_rgb, 255))

    # Pill tag cleanly centered at y=76
    f_pill = _load_font(26, bold=True)
    pill_txt = "REAL MUJOCO PHYSICS  •  0 TELEPORTS"
    pbb = dr.textbbox((0, 0), pill_txt, font=f_pill)
    tw_p, th_p = pbb[2] - pbb[0], pbb[3] - pbb[1]
    pw, ph = tw_p + 56, th_p + 26
    px0 = (CW - pw) // 2
    py0 = 76
    dr.rounded_rectangle([px0, py0, px0 + pw, py0 + ph], radius=ph // 2, fill=(*accent_rgb, 255))
    dr.text((px0 + (pw - tw_p) // 2 - pbb[0], py0 + (ph - th_p) // 2 - pbb[1]), pill_txt, font=f_pill, fill=(12, 14, 22, 255))

    # Bold hook headline (y = 140..280)
    f_head = _load_font(54, bold=True)
    lines = _wrap_lines(dr, headline.upper(), f_head, CW - 90)
    if len(lines) >= 3:
        f_head = _load_font(44, bold=True)
        lines = _wrap_lines(dr, headline.upper(), f_head, CW - 90)
    y_txt = 142 if len(lines) <= 2 else 134
    for ln in lines:
        bb = dr.textbbox((0, 0), ln, font=f_head)
        lw, lh = bb[2] - bb[0], bb[3] - bb[1]
        x_txt = (CW - lw) // 2 - bb[0]
        dr.text((x_txt + 3, y_txt + 3), ln, font=f_head, fill=(0, 0, 0, 220))
        dr.text((x_txt, y_txt), ln, font=f_head, fill=(255, 255, 255, 255))
        y_txt += lh + 14

    # Subline right under headline
    f_sub = _load_font(28, bold=False)
    sbb = dr.textbbox((0, 0), subline, font=f_sub)
    sw = sbb[2] - sbb[0]
    dr.text(((CW - sw) // 2 - sbb[0], 290), subline, font=f_sub, fill=(195, 210, 235, 255))

    # Thin divider between top hook & full 16:9 video (cutout: y = 340..948, height 608)
    dr.rectangle([0, 336, CW, 341], fill=(*accent_rgb, 235))

    # Strip divider between 16:9 video (340..948) and clean 2x robot cam (986..1506, height 520)
    dr.rectangle([0, 948, CW, 986], fill=(10, 12, 20, 252))
    dr.rectangle([0, 948, CW, 951], fill=(*accent_rgb, 180))
    dr.rectangle([0, 983, CW, 986], fill=(*accent_rgb, 180))
    f_lbl = _load_font(23, bold=True)
    lbl = "2X REAL-PHYSICS HUMANOID CAM (UNITREE G1)"
    lbb = dr.textbbox((0, 0), lbl, font=f_lbl)
    dr.text(((CW - (lbb[2] - lbb[0])) // 2 - lbb[0], 948 + (38 - (lbb[3] - lbb[1])) // 2 - lbb[1]), lbl, font=f_lbl, fill=(*accent_rgb, 255))

    # Bottom opaque CTA & safe-zone backdrop (y = 1506..1920)
    dr.rectangle([0, 1506, CW, CH], fill=(10, 12, 20, 248))
    dr.rectangle([0, 1506, CW, 1511], fill=(*accent_rgb, 225))

    # Telemetry / context badge (y = 1532)
    f_bad = _load_font(28, bold=True)
    bbb = dr.textbbox((0, 0), badge_text, font=f_bad)
    dr.text(((CW - (bbb[2] - bbb[0])) // 2 - bbb[0], 1532 - bbb[1]), badge_text, font=f_bad, fill=(230, 240, 255, 255))

    # Live CTA pill above TikTok/Shorts caption safe area (y = 1584..1646)
    f_cta = _load_font(29, bold=True)
    cta = "● LIVE NOW @your_channel  •  CHAT LIVE!"
    cbb = dr.textbbox((0, 0), cta, font=f_cta)
    tw_c, th_c = cbb[2] - cbb[0], cbb[3] - cbb[1]
    cw_p, ch_p = tw_c + 64, th_c + 28
    cx0 = (CW - cw_p) // 2
    cy0 = 1584
    dr.rounded_rectangle([cx0, cy0, cx0 + cw_p, cy0 + ch_p], radius=ch_p // 2, fill=(225, 36, 56, 255))
    dr.text((cx0 + (cw_p - tw_c) // 2 - cbb[0], cy0 + (ch_p - th_c) // 2 - cbb[1]), cta, font=f_cta, fill=(255, 255, 255, 255))

    im.save(out_png)
    im.close()


class RollingBuffer:
    """Zero-overhead Python MPEG-TS ring buffer reading directly from studio_relay /stream.ts."""

    def __init__(self, stream_url: str, ring_dir: Path, stop_ev: threading.Event) -> None:
        self.stream_url = stream_url
        self.ring_dir = ring_dir
        self.stop_ev = stop_ev
        self._lock = threading.Lock()
        self._ready_segs: collections.deque[Path] = collections.deque(maxlen=SEG_WRAP)
        self.ring_dir.mkdir(parents=True, exist_ok=True)
        for old in self.ring_dir.glob("seg_*.ts"):
            try:
                old.unlink()
            except Exception:
                pass
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def ready_count(self) -> int:
        with self._lock:
            return len(self._ready_segs)

    def _run(self) -> None:
        idx = 0
        while not self.stop_ev.is_set():
            resp = None
            try:
                resp = urllib.request.urlopen(self.stream_url, timeout=10)
                log(f"Rolling buffer attached to {self.stream_url} ({SEG_SECS}s x {SEG_WRAP} wrap, pure Python TS copy)")
                buf = bytearray()
                seg_start = time.time()
                while not self.stop_ev.is_set():
                    chunk = resp.read(188 * 128)
                    if not chunk:
                        break
                    buf.extend(chunk)
                    if (time.time() - seg_start) >= SEG_SECS and len(buf) >= 188 * 200:
                        n_full = (len(buf) // 188) * 188
                        out_p = self.ring_dir / f"seg_{idx % SEG_WRAP:03d}.ts"
                        tmp_p = self.ring_dir / f"seg_{idx % SEG_WRAP:03d}.tmp"
                        tmp_p.write_bytes(bytes(buf[:n_full]))
                        os.replace(tmp_p, out_p)
                        del buf[:n_full]
                        with self._lock:
                            if out_p in self._ready_segs:
                                self._ready_segs.remove(out_p)
                            self._ready_segs.append(out_p)
                        idx += 1
                        seg_start = time.time()
            except Exception as e:
                log(f"Rolling buffer reconnect ({e})")
            finally:
                if resp is not None:
                    try:
                        resp.close()
                    except Exception:
                        pass
            self.stop_ev.wait(timeout=2.0)

    def snapshot_recent_segments(self, n_segs: int = 6) -> list[Path]:
        """Copy the newest completed 3s MPEG-TS chunks atomically."""
        with self._lock:
            chosen = list(self._ready_segs)[-n_segs:]
        if len(chosen) < 2:
            return []
        snap_dir = self.ring_dir / f"snap_{int(time.time() * 1000)}"
        snap_dir.mkdir(parents=True, exist_ok=True)
        out: list[Path] = []
        for i, src in enumerate(chosen):
            dst = snap_dir / f"c_{i:02d}.ts"
            try:
                shutil.copy2(src, dst)
                out.append(dst)
            except Exception:
                pass
        return out


def render_vertical_clip(
    segs: list[Path],
    out_mp4: Path,
    headline: str,
    subline: str,
    badge_text: str,
    accent_rgb: tuple[int, int, int],
    max_dur_s: float = 17.5,
) -> bool:
    if not segs:
        return False
    work = segs[0].parent
    joined_ts = work / "joined.ts"
    ov_png = work / "overlay.png"
    try:
        with open(joined_ts, "wb") as jf:
            for p in segs:
                jf.write(p.read_bytes())
        build_overlay_png(ov_png, headline, subline, badge_text, accent_rgb)
        # Input is 1280x720 from studio_relay:
        # - Top full 16:9 frame (zero sliced UI!): scale 1080x608 at y=340
        # - Bottom 2x Robot Cam (pure center gameplay crop, zero HUD!): crop 640x308 at (320,180) -> scale 1080x520 at y=986
        fc = (
            "[0:v]setpts=PTS-STARTPTS,split=2[v1][v2];"
            "[v1]scale=1080:608:flags=lanczos,"
            "pad=1080:1920:0:340:color=#0a0c14[base];"
            "[v2]crop=640:308:320:180,scale=1080:520:flags=lanczos[cam2x];"
            "[base][cam2x]overlay=0:986[m1];"
            "[m1][1:v]overlay=0:0[vout];"
            "[0:a]asetpts=PTS-STARTPTS[aout]"
        )
        cmd = [
            "ffmpeg", "-y", "-nostdin", "-loglevel", "error",
            "-fflags", "+discardcorrupt+genpts",
            "-ss", "2.0",
            "-f", "mpegts", "-i", str(joined_ts),
            "-i", str(ov_png),
            "-t", f"{max_dur_s:.1f}",
            "-filter_complex", fc,
            "-map", "[vout]", "-map", "[aout]",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
            "-pix_fmt", "yuv420p", "-r", "30",
            "-c:a", "aac", "-b:a", "128k", "-ar", "44100", "-ac", "2",
            "-movflags", "+faststart",
            str(out_mp4),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=90)
        if res.returncode != 0 or not out_mp4.is_file() or out_mp4.stat().st_size < 100_000:
            log(f"Render failed ({res.returncode}): {res.stderr[:240]}")
            return False
        return True
    except Exception as e:
        log(f"Render exception: {e}")
        return False
    finally:
        shutil.rmtree(work, ignore_errors=True)


def append_manifest(entry: dict[str, Any]) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    mp = OUT_DIR / "manifest.json"
    items: list[dict[str, Any]] = []
    if mp.is_file():
        try:
            items = json.loads(mp.read_text(encoding="utf-8"))
        except Exception:
            items = []
    items.append(entry)
    # Auto-prune oldest low-priority periodic clips if > 40 files
    if len(items) > 40:
        periodic_idxs = [i for i, x in enumerate(items) if x.get("trigger") == "periodic_highlight"]
        while len(items) > 40 and periodic_idxs:
            idx = periodic_idxs.pop(0)
            old_f = OUT_DIR / str(items[idx].get("file", ""))
            if old_f.is_file():
                try:
                    old_f.unlink()
                except Exception:
                    pass
            items.pop(idx)
            periodic_idxs = [i - 1 for i in periodic_idxs]
    mp.write_text(json.dumps(items, indent=2), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--clip-now", action="store_true", help="Wait for 15s buffer and immediately render 1 highlight clip, then exit")
    ap.add_argument("--headline", default="", help="Optional custom headline for --clip-now")
    ap.add_argument("--periodic-min", type=float, default=20.0, help="Minutes between periodic action clips")
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    stop_ev = threading.Event()
    ring = RollingBuffer(RELAY_STREAM_URL, RING_DIR, stop_ev)
    render_q: queue.Queue[dict[str, Any]] = queue.Queue(maxsize=8)

    def _render_worker() -> None:
        while not stop_ev.is_set():
            try:
                job = render_q.get(timeout=1.0)
            except queue.Empty:
                continue
            wait_s = float(job.get("post_wait_s", 5.0))
            if wait_s > 0:
                stop_ev.wait(timeout=wait_s)
            segs = ring.snapshot_recent_segments(n_segs=int(job.get("n_segs", 6)))
            if not segs:
                log(f"Skipped {job['trigger']} — buffer not ready yet")
                continue
            ts_tag = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            slug = re.sub(r"[^a-z0-9_]+", "_", job["trigger"].lower()).strip("_")
            out_mp4 = OUT_DIR / f"clip_{ts_tag}_{slug}.mp4"
            ok = render_vertical_clip(
                segs,
                out_mp4,
                headline=job["headline"],
                subline=job["subline"],
                badge_text=job["badge"],
                accent_rgb=job.get("accent", (255, 196, 36)),
                max_dur_s=float(job.get("max_dur_s", 17.0)),
            )
            if ok:
                mb = round(out_mp4.stat().st_size / (1024 * 1024), 2)
                caption = (
                    f"{job['headline']} — 100% real-physics Unitree G1 in live Minecraft (0 teleports)! "
                    f"Watch & talk to it LIVE @your_channel "
                    f"#minecraft #robotics #ai #unitreeg1 #shorts #fyp"
                )
                entry = {
                    "file": out_mp4.name,
                    "path": str(out_mp4),
                    "size_mb": mb,
                    "created_at": datetime.datetime.now().isoformat(timespec="seconds"),
                    "trigger": job["trigger"],
                    "score": job.get("score", 50),
                    "headline": job["headline"],
                    "subline": job["subline"],
                    "caption": caption,
                }
                append_manifest(entry)
                log(f"SAVED VIRAL CLIP: {out_mp4.name} ({mb} MB) | {job['headline']}")

    threading.Thread(target=_render_worker, daemon=True).start()

    if args.clip_now:
        log("Waiting for 6 live 3s segments (~18s)...")
        t0_w = time.time()
        while ring.ready_count() < 6 and (time.time() - t0_w) < 35.0:
            time.sleep(0.5)
        log(f"Buffer ready with {ring.ready_count()} segments!")
        t = _fetch_json(TELEM_URL)
        dim = str(t.get("dim", "overworld"))
        cob = int(t.get("cobble", 0) or 0)
        up_pct = float(t.get("uptime_pct", 89.3) or 89.3)
        ms = t.get("milestones") or {}
        if args.headline:
            hl = args.headline
        elif dim == "the_nether":
            hl = "MY $16,000 ROBOT JUST ENTERED THE NETHER!"
        elif dim == "the_end":
            hl = "MY $16,000 ROBOT VS THE ENDER DRAGON!"
        else:
            hl = "REAL-PHYSICS ROBOT TRIES TO BEAT MINECRAFT!"
        sub = f"{'THE NETHER' if dim == 'the_nether' else dim.upper()}  •  LIVE ON TWITCH & YOUTUBE"
        badge = f"UPRIGHT {up_pct:.1f}%  •  {cob:,} BLOCKS MINED  •  0 TELEPORTS"
        accent = (255, 78, 52) if dim == "the_nether" else (255, 196, 36)
        render_q.put({
            "trigger": "nether_showcase" if dim == "the_nether" else "live_showcase",
            "score": 95,
            "headline": hl,
            "subline": sub,
            "badge": badge,
            "accent": accent,
            "post_wait_s": 0.0,
            "n_segs": 6,
            "max_dur_s": 16.5,
        })
        # Wait for render to finish
        for _ in range(90):
            if render_q.empty() and list(OUT_DIR.glob("clip_*.mp4")):
                time.sleep(1.5)
                break
            time.sleep(1.0)
        stop_ev.set()
        return

    # Continuous daemon mode
    prev_t: dict[str, Any] = {}
    prev_s: dict[str, Any] = {}
    down_since: float | None = None
    last_clip_ts: dict[str, float] = {}
    last_periodic = time.time() - (args.periodic_min * 60.0 - 90.0)  # First periodic clip ~90s after start
    y_hist: collections.deque[tuple[float, float]] = collections.deque(maxlen=25)
    log(f"Watching telemetry ({TELEM_URL}) & relay ({RELAY_STATUS_URL}) -> {OUT_DIR}")

    def _can_fire(trig: str, cd_s: float) -> bool:
        return (time.time() - last_clip_ts.get(trig, 0.0)) >= cd_s

    def _queue(trig: str, score: int, hl: str, sub: str, badge: str, accent: tuple[int, int, int], post_wait_s: float = 6.0) -> None:
        last_clip_ts[trig] = time.time()
        try:
            render_q.put_nowait({
                "trigger": trig, "score": score, "headline": hl, "subline": sub,
                "badge": badge, "accent": accent, "post_wait_s": post_wait_s, "n_segs": 6,
            })
            log(f"TRIGGERED [{trig}] (score={score}): {hl}")
        except queue.Full:
            pass

    while not stop_ev.is_set():
        t = _fetch_json(TELEM_URL)
        s = _fetch_json(RELAY_STATUS_URL)
        now = time.time()
        if t.get("ok"):
            dim = str(t.get("dim", "overworld"))
            pos = t.get("robot_pos") or [0.0, 0.0, 0.0]
            y_val = float(pos[1])
            upright = bool(t.get("upright", True))
            cob = int(t.get("cobble", 0) or 0)
            up_pct = float(t.get("uptime_pct", 89.0) or 89.0)
            ms = t.get("milestones") or {}
            prev_ms = prev_t.get("milestones") or {}
            job_hud = str((t.get("active_job") or {}).get("hud_text") or "")
            badge = f"{dim.upper()}  •  UPRIGHT {up_pct:.1f}%  •  {cob:,} COBBLE"
            accent = (255, 78, 52) if dim == "the_nether" else ((188, 92, 255) if dim == "the_end" else (255, 196, 36))

            y_hist.append((now, y_val))
            if not upright:
                if down_since is None:
                    down_since = now
            else:
                # 1. Epic ANY-Stuck recovery after >= 4s fallen
                if down_since is not None and (now - down_since) >= 4.0 and _can_fire("epic_getup_recovery", 120.0):
                    _queue(
                        "epic_getup_recovery", 85,
                        "KNOCKED DOWN. $16,000 ROBOT REFUSES TO STAY DOWN!",
                        "ANY-STUCK RL GET-UP POLICY  •  REAL MUJOCO PHYSICS",
                        badge, (56, 224, 152), post_wait_s=4.5,
                    )
                down_since = None

            if prev_t:
                # 2. Major milestone unlock / dimension jump
                if dim != str(prev_t.get("dim", dim)) and _can_fire("milestone_unlock", 25.0):
                    hl = f"MY $16,000 ROBOT JUST ENTERED {dim.replace('the_', 'THE ').upper()}!"
                    _queue("milestone_unlock", 100, hl, "ZERO TELEPORTS  •  100% REAL PHYSICS", badge, accent, post_wait_s=7.0)
                elif int(ms.get("portal_blocks_cast", 0) or 0) > int(prev_ms.get("portal_blocks_cast", 0) or 0) and _can_fire("milestone_unlock", 45.0):
                    n_ob = int(ms.get("portal_blocks_cast", 0))
                    _queue("milestone_unlock", 95, f"ROBOT CASTS OBSIDIAN #{n_ob}/10 FOR NETHER PORTAL!", "WATER BUCKET + LAVA  •  REAL ROBOT HANDS", badge, (188, 92, 255), post_wait_s=6.0)
                elif bool(ms.get("portal_lit")) and not bool(prev_ms.get("portal_lit")) and _can_fire("milestone_unlock", 20.0):
                    _queue("milestone_unlock", 100, "MY $16,000 ROBOT JUST LIT THE NETHER PORTAL!", "FLINT & STEEL  •  ZERO CHEATS", badge, (188, 92, 255), post_wait_s=7.0)
                elif int(ms.get("end_crystals_destroyed", 0) or 0) > int(prev_ms.get("end_crystals_destroyed", 0) or 0) and _can_fire("milestone_unlock", 25.0):
                    _queue("milestone_unlock", 100, "ROBOT DESTROYS AN END CRYSTAL LIVE!", "UNITREE G1 VS ENDER DRAGON", badge, (188, 92, 255), post_wait_s=6.0)
                elif bool(ms.get("dragon_slain")) and not bool(prev_ms.get("dragon_slain")) and _can_fire("milestone_unlock", 10.0):
                    _queue("milestone_unlock", 100, "A REAL-PHYSICS HUMANOID JUST BEAT MINECRAFT!", "ENDER DRAGON SLAIN  •  0 TELEPORTS", badge, (255, 215, 0), post_wait_s=8.0)

                # 3. Prone ceiling break or dramatic >= 3.5m climb
                if "PRONE-CEIL" in job_hud and _can_fire("prone_clutch", 150.0):
                    _queue("prone_clutch", 85, "TRAPPED UNDER ROCK — ROBOT MINES ITS OWN ESCAPE!", "PRONE REAL-PHYSICS PICKAXE SWINGS", badge, (255, 165, 36), post_wait_s=6.0)
                elif len(y_hist) >= 10 and (y_hist[-1][1] - y_hist[0][1]) >= 3.5 and _can_fire("climb_clutch", 240.0):
                    _queue("climb_clutch", 80, "HUMANOID ROBOT PARKOUR CLIMBS IN MINECRAFT!", "LOOPED-MOE PARKOUR POLICY  •  LIVE", badge, (68, 210, 255), post_wait_s=5.0)

            # 4. Human live chat Q&A moment!
            if s.get("ok") and prev_s.get("ok"):
                cur_rx = int((s.get("chat") or {}).get("total_rx", 0) or 0)
                prev_rx = int((prev_s.get("chat") or {}).get("total_rx", 0) or 0)
                bub = s.get("bubble") or {}
                if cur_rx > prev_rx and _can_fire("chat_qa_roast", 45.0):
                    _queue(
                        "chat_qa_roast", 95,
                        "CHAT ASKED MY $16,000 ROBOT THIS LIVE!",
                        "TYPE IN CHAT — IT ANSWERS YOU OUT LOUD",
                        badge, (68, 210, 255), post_wait_s=9.0,
                    )

            # 5. Periodic fresh showcase clip every N minutes when upright & active
            if upright and (now - last_periodic) >= (args.periodic_min * 60.0) and _can_fire("periodic_highlight", args.periodic_min * 60.0):
                last_periodic = now
                hl = "MY $16,000 ROBOT EXPLORES THE NETHER LIVE!" if dim == "the_nether" else "REAL-PHYSICS HUMANOID PLAYS MINECRAFT LIVE!"
                _queue("periodic_highlight", 60, hl, "UNITREE G1 IN MUJOCO  •  0 TELEPORTS", badge, accent, post_wait_s=4.0)

            prev_t = t
        if s.get("ok"):
            prev_s = s
        stop_ev.wait(timeout=1.0)


if __name__ == "__main__":
    main()
