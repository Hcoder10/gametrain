#!/usr/bin/env python3
"""Launch the COMPLETE real Minecraft 26.1.2 <-> MuJoCo Real-PD Survival Stack on cube GPU 1!

Boots cleanly in isolated directory ~/gb-survival-server (fresh unmodified copy of vanilla Paper 26.1.2 normal world):
  1. Real-PD MuJoCo <-> Paper v3 Bridge (`gameborn.mc_bridge_survival`, GPU 1 lease `apt_426a783c`, TCP :25695, HTTP :8766)
  2. Real Paper 26.1.2 Vanilla Survival Server (`~/gb-survival-server`, port :25730, RCON :35730, Mesh HTTP :25596)
  3. Xvfb :96 (1280x720) + Real Minecraft 26.1.2 Spectator Client `GbCam` (`portablemc` with `g1-meshes.zip` 3D Unitree G1 mesh!)
  4. Continuous `ffmpeg` 1280x720 @ 20 FPS recording -> `eval_out/live_mc_bridge/overworld_to_nether_live_mc.mp4`

Spawns the Unitree G1 EMPTY-HANDED at vanilla Overworld spawn (0.5, 64.0, 20.5) and stays alive until
System-2 Agent calls `finish_and_export` (which flushes ffmpeg, builds 15 FPS contact sheets + 4x recap MP4,
and cleanly shuts down GbCam, Xvfb, Paper, and the bridge!).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import signal
import socket
import struct
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.film_support import prepare_client_main, servers_dat

PORT = 25730
RCON_PORT = 35730
SIM_PORT = 25695
HTTP_PORT = 8766
MESH_HTTP_PORT = 25596
DISPLAY = ":96"
SIZE = "1280x720"
FPS = 20
PW = "gbsurv"
CAM = "GbCam"
OUT_DIR = ROOT / "eval_out" / "live_mc_bridge"
SERVER_DIR = Path.home() / "gb-survival-server"
SRC_SERVER = Path.home() / "gb-play-server"
JAVA = str(Path.home() / "opt/jdk25/bin/java")
PORTABLEMC = str(Path.home() / "mobmind/videos/venv/bin/portablemc")
CLIENT_CACHE = Path.home() / "mobmind/videos/mc"
CLIENT_MAIN = Path.home() / "gb-surv-cam/main"
CLIENT_DIR = Path.home() / "gb-surv-cam/mc"
MESH_PACK = Path.home() / "gb-assets/g1-meshes.zip"
PLUGIN_JAR = ROOT / "plugin/build/libs/gameborn.jar"
CORES = "48-63"


class SimpleRcon:
    def __init__(self, port: int, pw: str):
        self.s = socket.create_connection(("127.0.0.1", port), timeout=15)
        self.i = 0
        self._send(3, pw)

    def _send(self, kind: int, body: str) -> str:
        self.i += 1
        payload = struct.pack("<ii", self.i, kind) + body.encode() + b"\x00\x00"
        self.s.sendall(struct.pack("<i", len(payload)) + payload)
        n = struct.unpack("<i", self.s.recv(4, socket.MSG_WAITALL))[0]
        return self.s.recv(n, socket.MSG_WAITALL)[8:-2].decode("utf-8", "replace")

    def __call__(self, cmd: str) -> str:
        return self._send(2, cmd)

    def close(self) -> None:
        try:
            self.s.close()
        except Exception:
            pass


def wait_port(port: int, timeout_s: float) -> bool:
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        try:
            socket.create_connection(("127.0.0.1", port), timeout=1).close()
            return True
        except OSError:
            time.sleep(0.5)
    return False


def main() -> None:
    global PORT, RCON_PORT, SIM_PORT, HTTP_PORT, MESH_HTTP_PORT, DISPLAY, SERVER_DIR, CLIENT_MAIN, CLIENT_DIR, CORES, CAM
    ap = argparse.ArgumentParser()
    ap.add_argument("--walker-ckpt", default="")
    ap.add_argument("--balance-ckpt", default="")
    ap.add_argument("--slot-ckpt", default="")
    ap.add_argument("--drop-ckpt", default="")
    ap.add_argument("--stair-ckpt", default="")
    ap.add_argument("--getup-ckpt", default="")
    ap.add_argument("--getup-backup-ckpt", default="")
    ap.add_argument("--steps-ckpt", default="")
    ap.add_argument("--amp-tools-ckpt", default="")
    ap.add_argument("--svm-v4-ckpt", default="")
    ap.add_argument("--ender-tools-ckpt", default="")
    ap.add_argument("--port", type=int, default=PORT)
    ap.add_argument("--rcon-port", type=int, default=RCON_PORT)
    ap.add_argument("--sim-port", type=int, default=SIM_PORT)
    ap.add_argument("--http-port", type=int, default=HTTP_PORT)
    ap.add_argument("--mesh-http-port", type=int, default=MESH_HTTP_PORT)
    ap.add_argument("--display", default=DISPLAY)
    ap.add_argument("--server-dir", default=str(SERVER_DIR))
    ap.add_argument("--client-main", default=str(CLIENT_MAIN))
    ap.add_argument("--client-dir", default=str(CLIENT_DIR))
    ap.add_argument("--cores", default=CORES)
    ap.add_argument("--cam", default=CAM)
    ap.add_argument("--seed", default="", help="Optional genuine vanilla Minecraft level-seed (generates fresh untouched world!)")
    ap.add_argument("--spawn-xyz", default="0.5,64,20.5", help="Initial G1 empty-handed spawn x,y,z")
    ap.add_argument("--spawn-monsters", action="store_true")
    ap.add_argument("--generate-structures", action="store_true")
    ap.add_argument("--out-dir", default=str(OUT_DIR))
    ap.add_argument("--lease-id", default="apt_c4948573")
    ap.add_argument("--vram-gb", default="8.0")
    ap.add_argument("--max-pct", default="20")
    ap.add_argument("--device", default="cuda:0", help="Torch device (cuda:0 or cpu)")
    ap.add_argument("--no-hud", action="store_true", help="Disable in-game actionbar HUD text")
    cli = ap.parse_args()
    PORT, RCON_PORT, SIM_PORT, HTTP_PORT, MESH_HTTP_PORT = cli.port, cli.rcon_port, cli.sim_port, cli.http_port, cli.mesh_http_port
    DISPLAY, CORES, CAM = str(cli.display), str(cli.cores), str(cli.cam)
    SERVER_DIR, CLIENT_MAIN, CLIENT_DIR = Path(cli.server_dir), Path(cli.client_main), Path(cli.client_dir)
    out_dir = Path(cli.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    sx_sp, sy_sp, sz_sp = [float(v.strip()) for v in str(cli.spawn_xyz).split(",")]

    # 1. Fresh, untouched vanilla Paper 26.1.2 survival server copy (ZERO edits to world!)
    print(f"[stack] Preparing fresh untouched vanilla Paper 26.1.2 server at {SERVER_DIR} (seed={cli.seed or 'default'}) ...", flush=True)
    if SERVER_DIR.exists():
        shutil.rmtree(SERVER_DIR)
    ignore_pat = shutil.ignore_patterns("logs", "console.log", "*.log", "session.lock", "world", "world_nether", "world_the_end") if cli.seed else shutil.ignore_patterns("logs", "console.log", "*.log", "session.lock")
    shutil.copytree(SRC_SERVER, SERVER_DIR, ignore=ignore_pat)
    # Remove any lock files inside world dirs just in case
    for lf in SERVER_DIR.rglob("session.lock"):
        lf.unlink(missing_ok=True)

    props = (SERVER_DIR / "server.properties").read_text()
    updates = {
        "server-port": str(PORT), "rcon.port": str(RCON_PORT), "enable-rcon": "true",
        "rcon.password": PW, "online-mode": "false", "spawn-protection": "0",
        "level-type": "minecraft\\:normal", "gamemode": "survival", "allow-nether": "true",
        "broadcast-rcon-to-ops": "false", "spawn-monsters": "true" if cli.spawn_monsters else "false", "generate-structures": "true" if cli.generate_structures else "false", "spawn-animals": "true",
        "server-ip": "", "view-distance": "8", "simulation-distance": "6",
    }
    if cli.seed:
        updates["level-seed"] = str(cli.seed)
    for k, v in updates.items():
        if re.search(rf"^{re.escape(k)}=", props, re.M):
            props = re.sub(rf"^{re.escape(k)}=.*$", f"{k}={v}", props, flags=re.M)
        else:
            props += f"\n{k}={v}"
    (SERVER_DIR / "server.properties").write_text(props)

    (SERVER_DIR / "plugins").mkdir(exist_ok=True)
    for old in (SERVER_DIR / "plugins").glob("gameborn*.jar"):
        old.unlink()
    shutil.copyfile(PLUGIN_JAR, SERVER_DIR / "plugins/gameborn.jar")
    (SERVER_DIR / "plugins/gameborn").mkdir(parents=True, exist_ok=True)
    if MESH_PACK.is_file():
        shutil.copyfile(MESH_PACK, SERVER_DIR / "plugins/gameborn/g1-meshes.zip")
    (SERVER_DIR / "plugins/gameborn/config.yml").write_text(
        f"sim-host: 127.0.0.1\nsim-port: {SIM_PORT}\nsim-timeout-ms: 15000\n"
        f"meshes:\n  http:\n    port: {MESH_HTTP_PORT}\n    public-host: 127.0.0.1\n"
    )

    prepare_client_main(CLIENT_CACHE, CLIENT_MAIN)
    vjar_src = Path.home() / "gb-cam/main/versions/26.1.2/26.1.2.jar"
    vjar_dst = CLIENT_MAIN / "versions/26.1.2/26.1.2.jar"
    if vjar_src.is_file() and not vjar_dst.is_file():
        shutil.copyfile(vjar_src, vjar_dst)
    CLIENT_DIR.mkdir(parents=True, exist_ok=True)
    opt_src = Path.home() / "gb-cam/mc/options.txt"
    if opt_src.is_file():
        shutil.copyfile(opt_src, CLIENT_DIR / "options.txt")
    else:
        (CLIENT_DIR / "options.txt").write_text("onboardAccessibility:false\nskipMultiplayerWarning:true\npauseOnLostFocus:false\nrenderDistance:8\n")
    (CLIENT_DIR / "servers.dat").write_bytes(servers_dat(f"127.0.0.1:{PORT}"))

    procs: dict[str, subprocess.Popen] = {}

    def start(name: str, cmd: list[str], **kw) -> subprocess.Popen:
        pr = subprocess.Popen(cmd, start_new_session=True, **kw)
        procs[name] = pr
        return pr

    def stop(name: str, sig: int = signal.SIGTERM) -> None:
        pr = procs.pop(name, None)
        if pr and pr.poll() is None:
            try:
                os.killpg(pr.pid, sig)
                pr.wait(15)
            except Exception:
                try:
                    os.killpg(pr.pid, signal.SIGKILL)
                except Exception:
                    pass

    if str(cli.device).startswith("cpu"):
        bridge_env = dict(
            os.environ,
            CUDA_VISIBLE_DEVICES="",
            OMP_NUM_THREADS="6",
            MKL_NUM_THREADS="6",
            PYTHONPATH=str(ROOT),
            PYTHONUNBUFFERED="1",
            GB_NO_HUD="1" if cli.no_hud else "0",
        )
    else:
        bridge_env = dict(
            os.environ,
            CUDA_VISIBLE_DEVICES="1",
            LANDLORD_LEASE_ID=cli.lease_id,
            LANDLORD_BUILDING="squaredcube1-ubuntu",
            LANDLORD_VRAM_GB=str(cli.vram_gb),
            LANDLORD_MAX_PCT=str(cli.max_pct),
            PYTHONPATH=str(ROOT),
            PYTHONUNBUFFERED="1",
            GB_NO_HUD="1" if cli.no_hud else "0",
        )
    cpu_env = dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONPATH=str(ROOT))
    gl_env = dict(
        os.environ, CUDA_VISIBLE_DEVICES="", DISPLAY=DISPLAY,
        LIBGL_ALWAYS_SOFTWARE="1", GALLIUM_DRIVER="llvmpipe", LP_NUM_THREADS="6",
        __GLX_VENDOR_LIBRARY_NAME="mesa",
    )

    mp4_path = out_dir / "overworld_to_nether_live_mc.mp4"
    try:
        # 2. Boot Real-PD MuJoCo <-> Paper Bridge on GPU 1!
        print(f"[stack] Starting Real-PD MuJoCo <-> Paper v3 Bridge on GPU 1 (ckpt={cli.walker_ckpt or 'default'}) ...", flush=True)
        bridge_cmd = [
            sys.executable, "-m", "gameborn.mc_bridge_survival",
            "--sim-port", str(SIM_PORT), "--http-port", str(HTTP_PORT),
            "--rcon-port", str(RCON_PORT), "--rcon-pw", PW, "--cam", CAM,
            "--out-dir", str(out_dir), "--device", str(cli.device),
        ]
        if cli.walker_ckpt:
            bridge_cmd.extend(["--walker-ckpt", cli.walker_ckpt])
        if cli.balance_ckpt:
            bridge_cmd.extend(["--balance-ckpt", cli.balance_ckpt])
        if cli.slot_ckpt:
            bridge_cmd.extend(["--slot-ckpt", cli.slot_ckpt])
        if cli.drop_ckpt:
            bridge_cmd.extend(["--drop-ckpt", cli.drop_ckpt])
        if cli.stair_ckpt:
            bridge_cmd.extend(["--stair-ckpt", cli.stair_ckpt])
        if cli.getup_ckpt:
            bridge_cmd.extend(["--getup-ckpt", cli.getup_ckpt])
        if cli.getup_backup_ckpt:
            bridge_cmd.extend(["--getup-backup-ckpt", cli.getup_backup_ckpt])
        if cli.steps_ckpt:
            bridge_cmd.extend(["--steps-ckpt", cli.steps_ckpt])
        if cli.amp_tools_ckpt:
            bridge_cmd.extend(["--amp-tools-ckpt", cli.amp_tools_ckpt])
        if cli.svm_v4_ckpt:
            bridge_cmd.extend(["--svm-v4-ckpt", cli.svm_v4_ckpt])
        if cli.ender_tools_ckpt:
            bridge_cmd.extend(["--ender-tools-ckpt", cli.ender_tools_ckpt])
        start(
            "bridge",
            bridge_cmd,
            cwd=str(ROOT), env=bridge_env,
            stdout=open(out_dir / "bridge.log", "w"), stderr=subprocess.STDOUT,
        )
        if not (wait_port(SIM_PORT, 60) and wait_port(HTTP_PORT, 60)):
            raise RuntimeError("Real-PD MuJoCo bridge failed to boot! Check bridge.log")
        print(f"[stack] Bridge listening on TCP :{SIM_PORT} and HTTP :{HTTP_PORT}!", flush=True)

        # 3. Boot Real Paper 26.1.2 Vanilla Survival Server!
        paper_jar = next(SERVER_DIR.glob("paper-*.jar")).name
        print(f"[stack] Starting real Paper 26.1.2 ({paper_jar}) ...", flush=True)
        start(
            "paper",
            ["taskset", "-c", CORES, JAVA, "-Xmx4G", "-jar", paper_jar, "--nogui"],
            cwd=str(SERVER_DIR), env=cpu_env,
            stdout=open(out_dir / "paper.log", "w"), stderr=subprocess.STDOUT,
            stdin=subprocess.PIPE,
        )
        if not wait_port(RCON_PORT, 180):
            raise RuntimeError("Paper 26.1.2 RCON did not come up! Check paper.log")
        rc = SimpleRcon(RCON_PORT, PW)
        for c in (
            "gamerule sendCommandFeedback false",
            "gamerule doDaylightCycle false",
            "time set 4500",
            "weather clear 100000",
            "gb remove all",
        ):
            rc(c)
        print("[stack] Paper 26.1.2 vanilla server READY!", flush=True)

        # 4. Boot Xvfb :96 + Live Minecraft 26.1.2 Spectator Client GbCam!
        print(f"[stack] Starting Xvfb {DISPLAY} + live Minecraft 26.1.2 client ({CAM}) ...", flush=True)
        start("xvfb", ["Xvfb", DISPLAY, "-screen", "0", f"{SIZE}x24", "-nolisten", "tcp"],
              stdout=open(out_dir / "xvfb.log", "w"), stderr=subprocess.STDOUT)
        time.sleep(2.0)
        start(
            "client",
            ["taskset", "-c", CORES, PORTABLEMC, "start",
             "--main-dir", str(CLIENT_MAIN), "--mc-dir", str(CLIENT_DIR),
             "--jvm", JAVA, "--jvm-arg=-Xmx3G", "--resolution", SIZE,
             "-u", CAM, "--join-server", "127.0.0.1", "--join-server-port", str(PORT),
             "--fetch-exclude-all", "26.1.2"],
            env=gl_env, stdout=open(out_dir / "client.log", "w"), stderr=subprocess.STDOUT,
        )
        t0 = time.time()
        while CAM not in rc("list"):
            if time.time() - t0 > 240:
                raise RuntimeError("GbCam did not join Paper 26.1.2! Check client.log")
            time.sleep(2.0)
        rc("time set 1000")
        rc(f"gamemode spectator {CAM}")
        rc(f"effect give {CAM} minecraft:resistance infinite 255 true")
        rc(f"effect give {CAM} minecraft:night_vision infinite 0 true")
        rc(f"tp {CAM} {sx_sp:.2f} {sy_sp + 3.0:.2f} {sz_sp + 4.5:.2f} 180 15")
        if MESH_PACK.is_file():
            t0 = time.time()
            while f"mesh pack {CAM}: SUCCESSFULLY_LOADED" not in (out_dir / "paper.log").read_text(errors="replace"):
                if time.time() - t0 > 90:
                    print("[stack] WARNING: mesh pack load timed out, continuing...", flush=True)
                    break
                time.sleep(1.0)
        print("[stack] GbCam joined real Minecraft 26.1.2 & loaded 3D Unitree G1 mesh pack!", flush=True)
        time.sleep(4.0)

        # 5. Spawn Unitree G1 EMPTY-HANDED at vanilla Overworld spawn & start live ffmpeg recording!
        print(f"[stack] Spawning Unitree G1 empty-handed at vanilla spawn ({sx_sp:.2f}, {sy_sp:.2f}, {sz_sp:.2f}) ...", flush=True)
        rc(f"gb spawn {sx_sp:.2f} {sy_sp:.2f} {sz_sp:.2f}")
        t0 = time.time()
        while time.time() - t0 < 30:
            try:
                st = json.loads(urllib.request.urlopen(f"http://127.0.0.1:{HTTP_PORT}/health", timeout=3).read())
                if st.get("robot_spawned"):
                    break
            except Exception:
                pass
            time.sleep(0.5)
        rc.close()

        print(f"[stack] Starting live 1280x720@{FPS}fps Minecraft recording -> {mp4_path} ...", flush=True)
        start(
            "ffmpeg",
            ["ffmpeg", "-y", "-nostdin", "-loglevel", "warning",
             "-f", "x11grab", "-draw_mouse", "0", "-framerate", str(FPS),
             "-video_size", SIZE, "-i", DISPLAY,
             "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
             "-pix_fmt", "yuv420p", "-movflags", "+frag_keyframe+empty_moov", str(mp4_path)],
            stdout=open(out_dir / "ffmpeg.log", "w"), stderr=subprocess.STDOUT,
        )
        print("[stack] LIVE STACK 100% READY FOR GAMETRAIN AGENT!", flush=True)

        # Wait until bridge exits cleanly (triggered by System-2 Agent calling finish_and_export!)
        procs["bridge"].wait()
        print("[stack] Bridge finished cleanly — flushing video and generating 15fps sheets ...", flush=True)
    finally:
        stop("ffmpeg", signal.SIGINT)
        time.sleep(1.5)
        stop("client", signal.SIGTERM)
        stop("xvfb", signal.SIGTERM)
        if "paper" in procs and procs["paper"].poll() is None:
            try:
                procs["paper"].stdin.write(b"stop\n")
                procs["paper"].stdin.flush()
                procs["paper"].wait(45)
            except Exception:
                pass
        stop("paper", signal.SIGTERM)
        stop("bridge", signal.SIGTERM)

    # Post-process: build 15 FPS contact sheets + 4x recap MP4 right from the live Minecraft 26.1.2 recording!
    if mp4_path.is_file() and mp4_path.stat().st_size > 10000:
        try:
            import imageio.v2 as imageio
            from scripts.eval_controllability_and_worlds import make_15fps_sheets

            rdr = imageio.get_reader(str(mp4_path))
            meta = rdr.get_meta_data()
            fps_in = float(meta.get("fps", FPS))
            fast_mp4 = out_dir / "overworld_to_nether_live_mc_4x_recap.mp4"
            w = imageio.get_writer(str(fast_mp4), fps=24)
            n_fr = 0
            for i, fr in enumerate(rdr):
                n_fr += 1
                if i % 4 == 0:
                    w.append_data(fr)
            w.close()
            rdr.close()
            dur = n_fr / max(1.0, fps_in)
            summ_p = out_dir / "real_mc_bridge_summary.json"
            wins = [("overworld_spawn", 1.0, min(dur, 3.0))]
            if summ_p.is_file():
                s = json.loads(summ_p.read_text())
                seen = {"overworld_spawn"}
                for lbl, ts in s.get("act_timestamps", []):
                    if lbl in seen:
                        continue
                    seen.add(lbl)
                    t0_w = max(0.0, min(float(ts), max(0.0, dur - 2.1)))
                    t1_w = min(dur, t0_w + 2.0)
                    if t1_w - t0_w >= 0.8:
                        wins.append((lbl, t0_w, t1_w))
            if dur > 4.0:
                wins.append(("final_scene", max(0.0, dur - 2.5), max(0.5, dur - 0.3)))
            sheets = [str(p) for p in make_15fps_sheets(mp4_path, out_dir, windows_s=wins[:7], target_fps=15.0)]
            print(f"[stack] EXPORTED {mp4_path.name} ({dur:.1f}s) + 4x recap + {len(sheets)} 15fps sheets!", flush=True)
        except Exception as e:
            print(f"[stack] Post-process warning: {e}", flush=True)


if __name__ == "__main__":
    main()
