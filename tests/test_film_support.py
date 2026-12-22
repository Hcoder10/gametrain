"""The camera must load the pack, and geometry comparisons must replay one exact pose."""
import io
import json
import socket
import socketserver
import struct
import threading

from scripts.film_support import PoseProxy, servers_dat, summon_opponent


def test_camera_server_entry_enables_resource_packs():
    stream = io.BytesIO(servers_dat("127.0.0.1:25702"))

    def number(fmt):
        return struct.unpack(fmt, stream.read(struct.calcsize(fmt)))[0]

    def string():
        return stream.read(number(">H")).decode()

    def tag(kind):
        if kind == 1:
            return number(">b")
        if kind == 8:
            return string()
        if kind == 9:
            element = number(">b")
            return [tag(element) for _ in range(number(">i"))]
        if kind == 10:
            result = {}
            while (child := number(">b")):
                name = string()
                result[name] = tag(child)
            return result
        raise AssertionError(f"unexpected NBT tag {kind}")

    assert number(">b") == 10 and string() == ""
    entry, = tag(10)["servers"]
    assert entry == dict(ip="127.0.0.1:25702", name="gameborn film", hidden=0, acceptTextures=1)
    assert stream.read() == b""


def test_geometry_proxy_freezes_the_simulation_and_replays_exactly_one_pose():
    ticks = []

    class Handler(socketserver.StreamRequestHandler):
        def handle(self):
            for line in self.rfile:
                if json.loads(line)["op"] == "hello":
                    reply = dict(op="welcome", block_metres=0.7323)
                else:
                    ticks.append(len(ticks) + 1)
                    reply = dict(op="poses", robots=[dict(id=1, bodies=[[ticks[-1], 2, 3, 1, 0, 0, 0]])],
                                 need=[], moves=[], hits=[])
                self.wfile.write(json.dumps(reply).encode() + b"\n")
                self.wfile.flush()

    with socketserver.ThreadingTCPServer(("127.0.0.1", 0), Handler) as sim:
        threading.Thread(target=sim.serve_forever, daemon=True).start()
        proxy = PoseProxy(sim.server_address[1])
        try:
            with socket.create_connection(("127.0.0.1", proxy.port)) as client, client.makefile("rwb") as wire:
                def call(op):
                    wire.write(json.dumps(dict(op=op)).encode() + b"\n")
                    wire.flush()
                    return json.loads(wire.readline())

                welcome = call("hello")
                pose = call("tick")
                snapshot = proxy.freeze()
                assert snapshot == dict(welcome=welcome, pose=pose)
                for _ in range(5):
                    assert call("tick") == pose
                assert ticks == [1], "no physics steps while comparing views"
                proxy.resume()
                assert call("tick")["robots"][0]["bodies"][0][0] == 2
                assert snapshot["pose"] == pose, "the saved evidence stays unchanged"
        finally:
            proxy.close()
            sim.shutdown()


def test_opponents_prefer_mannequins_and_fall_back_when_unsupported():
    for supported in (True, False):
        commands = []

        def rc(command):
            commands.append(command)
            if command.startswith("execute"):
                return "UUID: [I; 1, 2, 3, 4]" if supported or any("summon minecraft:husk" in c for c in commands) else ""
            return ""
        assert summon_opponent(rc, 1, 64, 2) == ("minecraft:mannequin" if supported else "minecraft:husk")
        assert commands[0].startswith("summon minecraft:mannequin ")
        assert commands[-1].endswith("weapon.mainhand with minecraft:iron_sword")
