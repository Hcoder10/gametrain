"""Small helpers for the isolated filming client and repeatable display geometry checks."""
import copy
import json
import shutil
import socket
import socketserver
import struct
import threading
from pathlib import Path


def servers_dat(address: str, accept: bool = True) -> bytes:
    """The dedicated camera's server entry, in vanilla's uncompressed NBT format."""
    def string(value):
        raw = value.encode("utf-8")
        return struct.pack(">H", len(raw)) + raw

    entry = b"\x01" + string("hidden") + b"\x00"
    entry += b"\x08" + string("ip") + string(address)
    entry += b"\x08" + string("name") + string("gameborn film")
    entry += b"\x01" + string("acceptTextures") + bytes([int(accept)]) + b"\x00"
    return b"\x0a" + string("") + b"\x09" + string("servers") + b"\x0a" + struct.pack(">i", 1) + entry + b"\x00"


def prepare_client_main(source: Path, target: Path):
    """Own launcher metadata; reuse cached binaries read-only with --fetch-exclude-all.

    The launcher can rewrite version/index JSON and unpack natives in its main directory. Neither
    operation may reach the shared client. Asset objects and libraries are only read by this run.
    """
    target.mkdir(parents=True, exist_ok=True)
    for name in ("versions", "assets/indexes", "assets/log_configs"):
        if not (target / name).exists():
            shutil.copytree(source / name, target / name)
    for name in ("libraries", "assets/objects"):
        if not (target / name).exists():
            (target / name).symlink_to(source / name, target_is_directory=True)


class PoseProxy:
    """Forward the simulation protocol; optionally replay exactly one tick for PNG comparisons.

    Physics advances only on tick requests. While frozen the real simulation receives no ticks,
    but Paper and /gb view keep working. The saved welcome and pose describe exactly what was drawn.
    """
    def __init__(self, sim_port, on_exchange=None):
        self.lock = threading.Lock()
        self.welcome = self.last = self.frozen = None
        owner = self

        class Handler(socketserver.StreamRequestHandler):
            def handle(self):
                with socket.create_connection(("127.0.0.1", sim_port), timeout=30) as upstream:
                    with upstream.makefile("rwb") as sim:
                        for line in self.rfile:
                            request = json.loads(line)
                            with owner.lock:
                                if request["op"] == "tick" and owner.frozen is not None:
                                    reply = owner.frozen
                                else:
                                    sim.write(line)
                                    sim.flush()
                                    reply = json.loads(sim.readline())
                                    if reply.get("op") == "welcome":
                                        owner.welcome = reply
                                    if reply.get("op") == "poses":
                                        owner.last = reply
                                if on_exchange is not None:
                                    on_exchange(request, reply)
                                self.wfile.write(json.dumps(reply).encode() + b"\n")
                                self.wfile.flush()

        self.server = socketserver.ThreadingTCPServer(("127.0.0.1", 0), Handler)
        self.server.daemon_threads = True
        self.port = self.server.server_address[1]
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def freeze(self):
        with self.lock:
            if not self.last or not self.last.get("robots"):
                raise RuntimeError("no robot pose to freeze")
            self.frozen = copy.deepcopy(self.last)
            for key in ("hits", "moves", "need"):
                self.frozen[key] = []
            return dict(welcome=self.welcome, pose=self.frozen)

    def resume(self):
        with self.lock:
            self.frozen = None

    def close(self):
        self.server.shutdown()
        self.server.server_close()


def summon_opponent(rc, x, y, z, tag="gbtarget"):
    """Prefer the server's player-shaped mannequin; older servers fall back to a sun-safe husk.

    Check entity existence, not localized command output. Each caller owns its tag in its isolated server.
    """
    for kind in ("minecraft:mannequin", "minecraft:husk"):
        reply = rc(f'summon {kind} {x} {y} {z} '
                   f'{{NoAI:1b,Health:20f,PersistenceRequired:1b,Silent:1b,Tags:["{tag}"]}}')
        found = rc(f'execute if entity @e[tag={tag},limit=1] run data get entity @e[tag={tag},limit=1] UUID')
        if "[I;" in found:
            rc(f'item replace entity @e[tag={tag},limit=1] weapon.mainhand with minecraft:iron_sword')
            return kind
    raise RuntimeError(f"could not summon an opponent: {reply}")
