#!/usr/bin/env python3
"""On-demand, broadcast-spec 720p30 H.264 (CBR, 2s GOP) + silent AAC MPEG-TS server for Xvfb :96.

Zero GPU usage, ~0% CPU when idle (spawns ffmpeg only while >=1 client is connected to /live.ts).
Endpoints:
  GET /live.ts     - MPEG-TS stream (1280x720 @ 30fps H.264 Main yuv420p CBR + AAC 44.1kHz stereo 128k)
  GET /health      - JSON encoder/client status
  GET /telemetry   - Cached (3s TTL) summary from local bridge HTTP :8766 (read-only, optional)
"""
from __future__ import annotations

import argparse
import json
import queue
import re
import socket
import struct
import subprocess
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

TS_PKT = 188
CHUNK_BYTES = TS_PKT * 64  # 12,032 B aligned to MPEG-TS packet boundary


class ReuseThreadingHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True


class BroadcastHub:
    def __init__(self, display: str, fps: int, bitrate_k: int, maxrate_k: int, audio_k: int, threads: int, idle_grace_s: float) -> None:
        self.display = display
        self.fps = fps
        self.bitrate_k = bitrate_k
        self.maxrate_k = maxrate_k
        self.audio_k = audio_k
        self.threads = threads
        self.idle_grace_s = idle_grace_s
        self.lock = threading.Lock()
        self.clients: set[queue.Queue[bytes]] = set()
        self.proc: subprocess.Popen[bytes] | None = None
        self.enc_started_at: float | None = None
        self.last_client_at: float = 0.0
        self.last_chunk_at: float = 0.0
        self.bytes_out: int = 0
        self.dropped_chunks: int = 0
        self.starts: int = 0
        self.last_err: str = ""
        self._stop = threading.Event()
        self._wake = threading.Event()
        self._thread = threading.Thread(target=self._run_loop, daemon=True)
        self._thread.start()

    def subscribe(self) -> queue.Queue[bytes]:
        q: queue.Queue[bytes] = queue.Queue(maxsize=96)
        with self.lock:
            self.clients.add(q)
            self.last_client_at = time.time()
        self._wake.set()
        return q

    def unsubscribe(self, q: queue.Queue[bytes]) -> None:
        with self.lock:
            self.clients.discard(q)
            if not self.clients:
                self.last_client_at = time.time()
        self._wake.set()

    def _build_cmd(self) -> list[str]:
        gop = max(1, self.fps * 2)  # exact 2.0s keyframe interval (Twitch / YouTube / X Live)
        buf_k = self.maxrate_k * 2
        return [
            "ffmpeg", "-nostdin", "-loglevel", "warning",
            "-thread_queue_size", "512",
            "-f", "x11grab", "-draw_mouse", "0",
            "-framerate", str(self.fps),
            "-video_size", "1280x720",
            "-i", self.display,
            "-thread_queue_size", "512",
            "-f", "lavfi", "-i", "anullsrc=channel_layout=stereo:sample_rate=44100",
            "-map", "0:v:0", "-map", "1:a:0",
            "-c:v", "libx264", "-preset", "veryfast", "-tune", "zerolatency",
            "-profile:v", "main", "-level", "3.1", "-pix_fmt", "yuv420p",
            "-threads", str(self.threads),
            "-r", str(self.fps), "-vsync", "cfr",
            "-g", str(gop), "-keyint_min", str(gop), "-sc_threshold", "0",
            "-b:v", f"{self.bitrate_k}k",
            "-minrate", f"{self.bitrate_k}k",
            "-maxrate", f"{self.maxrate_k}k",
            "-bufsize", f"{buf_k}k",
            "-x264-params", "nal-hrd=cbr:force-cfr=1:repeat-headers=1",
            "-c:a", "aac", "-b:a", f"{self.audio_k}k", "-ar", "44100", "-ac", "2",
            "-f", "mpegts", "-mpegts_flags", "+resend_headers+pat_pmt_at_frames",
            "-flush_packets", "1",
            "pipe:1",
        ]

    def _stop_proc(self) -> None:
        with self.lock:
            pr = self.proc
            self.proc = None
            self.enc_started_at = None
        if pr is not None and pr.poll() is None:
            try:
                pr.terminate()
                pr.wait(timeout=3.0)
            except Exception:
                try:
                    pr.kill()
                    pr.wait(timeout=2.0)
                except Exception:
                    pass

    def _stderr_drain(self, pipe: Any) -> None:
        try:
            for raw in iter(pipe.readline, b""):
                line = raw.decode("utf-8", errors="replace").strip()
                if line:
                    with self.lock:
                        self.last_err = line[-240:]
        except Exception:
            pass

    def _has_demand(self) -> bool:
        with self.lock:
            if self.clients:
                return True
            if self.proc is not None and (time.time() - self.last_client_at) < self.idle_grace_s:
                return True
            return False

    def _run_loop(self) -> None:
        while not self._stop.is_set():
            if not self._has_demand():
                self._stop_proc()
                self._wake.wait(timeout=0.5)
                self._wake.clear()
                continue

            cmd = self._build_cmd()
            try:
                pr = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=0)
            except Exception as exc:
                with self.lock:
                    self.last_err = f"spawn_error: {exc}"
                time.sleep(1.0)
                continue

            with self.lock:
                self.proc = pr
                self.enc_started_at = time.time()
                self.starts += 1
                self.last_err = ""

            assert pr.stdout is not None and pr.stderr is not None
            threading.Thread(target=self._stderr_drain, args=(pr.stderr,), daemon=True).start()

            buf = bytearray()
            try:
                while not self._stop.is_set():
                    if not self._has_demand():
                        break
                    chunk = pr.stdout.read(CHUNK_BYTES)
                    if not chunk:
                        break
                    buf.extend(chunk)
                    n_full = (len(buf) // TS_PKT) * TS_PKT
                    if n_full == 0:
                        continue
                    out = bytes(buf[:n_full])
                    del buf[:n_full]
                    now = time.time()
                    with self.lock:
                        self.bytes_out += n_full
                        self.last_chunk_at = now
                        subs = list(self.clients)
                    for q in subs:
                        try:
                            q.put_nowait(out)
                        except queue.Full:
                            with self.lock:
                                self.dropped_chunks += 1
            except Exception as exc:
                with self.lock:
                    self.last_err = f"read_error: {exc}"
            finally:
                self._stop_proc()

            if self._has_demand() and not self._stop.is_set():
                time.sleep(0.8)

    def status(self) -> dict[str, Any]:
        now = time.time()
        with self.lock:
            running = self.proc is not None and self.proc.poll() is None
            return {
                "ok": True,
                "display": self.display,
                "clients": len(self.clients),
                "encoder_running": running,
                "encoder_uptime_s": round(now - self.enc_started_at, 1) if (running and self.enc_started_at) else 0.0,
                "last_chunk_age_s": round(now - self.last_chunk_at, 2) if self.last_chunk_at else None,
                "fps": self.fps,
                "bitrate_k": self.bitrate_k,
                "maxrate_k": self.maxrate_k,
                "audio_k": self.audio_k,
                "bytes_out": self.bytes_out,
                "dropped_chunks": self.dropped_chunks,
                "encoder_starts": self.starts,
                "last_err": self.last_err,
            }


class _MiniRcon:
    def __init__(self, host: str = "127.0.0.1", port: int = 35730, pw: str = "gbsurv") -> None:
        self.host, self.port, self.pw = host, port, pw
        self.sock: socket.socket | None = None
        self.rid = 1

    def _close(self) -> None:
        if self.sock is not None:
            try:
                self.sock.close()
            except Exception:
                pass
            self.sock = None

    def _xfer(self, typ: int, body: str) -> str:
        assert self.sock is not None
        self.rid = (self.rid + 1) & 0x3FFFFFFF
        rid = self.rid
        b = body.encode("utf-8") + b"\x00\x00"
        self.sock.sendall(struct.pack("<iii", len(b) + 8, rid, typ) + b)
        hdr = b""
        while len(hdr) < 4:
            c = self.sock.recv(4 - len(hdr))
            if not c:
                raise ConnectionError("eof")
            hdr += c
        ln, = struct.unpack("<i", hdr)
        buf = b""
        while len(buf) < ln:
            c = self.sock.recv(ln - len(buf))
            if not c:
                raise ConnectionError("eof")
            buf += c
        return buf[8:-2].decode("utf-8", errors="replace")

    def cmd(self, text: str) -> str:
        for _ in range(2):
            try:
                if self.sock is None:
                    self.sock = socket.create_connection((self.host, self.port), timeout=1.5)
                    self.sock.settimeout(1.5)
                    self._xfer(3, self.pw)
                return self._xfer(2, text)
            except Exception:
                self._close()
        return ""


class CamTracker:
    """Cached (0.15s TTL) exact GbCam1 3D eye pose & rotation via local PaperMC RCON."""
    _NUM = re.compile(r"[-+]?\d+(?:\.\d+)?")

    def __init__(self, rcon_port: int = 35730, cam_name: str = "GbCam1", ttl_s: float = 0.15) -> None:
        self.rc = _MiniRcon("127.0.0.1", rcon_port, "gbsurv")
        self.cam_name = cam_name
        self.ttl_s = ttl_s
        self.lock = threading.Lock()
        self.at = 0.0
        self.data: dict[str, Any] = {"ok": False}

    def get(self) -> dict[str, Any]:
        now = time.time()
        with self.lock:
            if now - self.at < self.ttl_s:
                return dict(self.data)
            try:
                ps = self.rc.cmd(f"data get entity {self.cam_name} Pos")
                rs = self.rc.cmd(f"data get entity {self.cam_name} Rotation")
                p_idx = ps.find("[")
                r_idx = rs.find("[")
                if p_idx >= 0 and r_idx >= 0:
                    px, py, pz = [float(x) for x in self._NUM.findall(ps[p_idx:])[:3]]
                    yaw, pitch = [float(x) for x in self._NUM.findall(rs[r_idx:])[:2]]
                    self.data = {
                        "ok": True,
                        "eye": [px, py + 1.62, pz],
                        "yaw_deg": yaw,
                        "pitch_deg": pitch,
                        "vfov_deg": 80.0,
                        "ts": now,
                    }
            except Exception:
                pass
            self.at = now
            return dict(self.data)


class TelemetryCache:
    def __init__(self, ttl_s: float = 3.0) -> None:
        self.ttl_s = ttl_s
        self.lock = threading.Lock()
        self.at = 0.0
        self.data: dict[str, Any] = {"ok": False}

    def get(self) -> dict[str, Any]:
        now = time.time()
        with self.lock:
            if now - self.at < self.ttl_s:
                return dict(self.data)
        try:
            req = urllib.request.Request(
                "http://127.0.0.1:8766/tool",
                data=json.dumps({"name": "observe", "args": {}}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=2.0) as resp:
                raw = json.loads(resp.read().decode("utf-8", errors="replace"))
            ms = raw.get("milestones", {})
            inv = raw.get("inventory", {})
            up = raw.get("uptime", {})
            pos = raw.get("robot_pos", [0, 0, 0])
            try:
                with urllib.request.urlopen("http://127.0.0.1:8766/ui_state", timeout=1.0) as ur:
                    ui = json.loads(ur.read().decode("utf-8", errors="replace"))
            except Exception:
                ui = {}
            aj = ui.get("active_job") or {}
            out = {
                "ok": True,
                "dim": raw.get("dimension", "overworld"),
                "robot_pos": pos,
                "milestones": ms,
                "total_steps": up.get("total_steps", 0),
                "active_job": {"name": aj.get("name"), "phase": aj.get("phase"), "hud_text": aj.get("hud_text")},
                "y": int(round(pos[1])) if len(pos) >= 2 else 0,
                "upright": bool(raw.get("upright", True)),
                "uptime_pct": up.get("upright_pct", 0.0),
                "falls": up.get("fall_events", 0),
                "cobble": inv.get("cobblestone", 0),
                "iron": inv.get("iron_ingot", 0),
                "raw_iron": inv.get("raw_iron", 0),
                "bucket": inv.get("bucket", 0),
                "flint_steel": inv.get("flint_and_steel", 0),
                "pick_tier": raw.get("pickaxe_tier", 0),
                "iron_smelted": bool(ms.get("iron_smelted", False)),
                "portal_lit": bool(ms.get("portal_lit", False)),
                "nether": bool(ms.get("nether_entered", False)),
                "assist_N": raw.get("physics", {}).get("assist_N", 0.0),
                "neq": raw.get("physics", {}).get("neq", 0),
            }
        except Exception:
            out = {"ok": False}
        with self.lock:
            self.at = now
            self.data = out
            return dict(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8097)
    ap.add_argument("--display", default=":96")
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--bitrate-k", type=int, default=3500)
    ap.add_argument("--maxrate-k", type=int, default=3500)
    ap.add_argument("--audio-k", type=int, default=128)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--idle-grace-s", type=float, default=3.0)
    args = ap.parse_args()

    hub = BroadcastHub(args.display, args.fps, args.bitrate_k, args.maxrate_k, args.audio_k, args.threads, args.idle_grace_s)
    telem = TelemetryCache(ttl_s=0.35)
    cam = CamTracker(rcon_port=35730, cam_name='GbCam1', ttl_s=0.14)

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_HEAD(self) -> None:
            path = self.path.split("?", 1)[0]
            if path in ("/health", "/telemetry"):
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
            elif path == "/live.ts":
                self.send_response(200)
                self.send_header("Content-Type", "video/mp2t")
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
            else:
                self.send_response(404)
                self.end_headers()

        def do_GET(self) -> None:
            path = self.path.split("?", 1)[0]
            if path == "/health":
                body = json.dumps(hub.status()).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)
            elif path == "/telemetry":
                body = json.dumps(telem.get()).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)
            elif path == "/cam":
                c = cam.get()
                t = telem.get()
                c["robot_pos"] = t.get("robot_pos")
                c["upright"] = t.get("upright", True)
                body = json.dumps(c).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)
            elif path == "/live.ts":
                self.send_response(200)
                self.send_header("Content-Type", "video/mp2t")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Connection", "close")
                self.end_headers()
                self.close_connection = True
                try:
                    self.connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                except Exception:
                    pass
                q = hub.subscribe()
                try:
                    while True:
                        try:
                            chunk = q.get(timeout=5.0)
                        except queue.Empty:
                            continue
                        self.wfile.write(chunk)
                        self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError, OSError):
                    pass
                finally:
                    hub.unsubscribe(q)
            else:
                self.send_response(404)
                self.send_header("Content-Length", "0")
                self.end_headers()

        def log_message(self, fmt: str, *a: Any) -> None:
            return

    srv = ReuseThreadingHTTPServer((args.host, args.port), Handler)
    print(f"[broadcast-feed] Listening on {args.host}:{args.port} (display={args.display}, {args.fps}fps, {args.bitrate_k}k CBR, on-demand)", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
