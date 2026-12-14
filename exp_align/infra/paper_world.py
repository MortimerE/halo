"""One disposable PaperMC arena. Keep its console private and its game socket on loopback."""

import hashlib
import os
import queue
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
from contextlib import contextmanager
from pathlib import Path

from exp_align.environments.minecraft import rcon_director, verification
from exp_align.environments.minecraft.decision_arena import Arena

PAPER = "35e2dfa66b3491b9d2f0bb033679fa5aca1e1fdf097e7a06a80ce8afeda5c214"
VANILLA = "08abf384c48afb9e822144ad8a99166482857994389269e26c6a04c6c91d9171"
MOJANG = "mojang_1.21.6.jar"
BUILD = verification.PAPER_VERSION + "48-main@4d854e6 "
PROPERTIES = """server-ip=127.0.0.1
server-port=25565
online-mode=false
enforce-secure-profile=false
enable-rcon=false
enable-query=false
spawn-protection=0
level-type=minecraft:flat
level-seed=42
generate-structures=false
view-distance=4
simulation-distance=4
difficulty=peaceful
gamemode=survival
max-players=2
"""


class ConsoleArena(Arena):
    """Use the private child console for the same staged commands and count-only probes as RCON."""

    port = "25565"

    def __init__(self, process):
        self.process = process
        self.lines = queue.Queue()
        threading.Thread(target=self._read, daemon=True).start()
        deadline = time.monotonic() + 120
        self.build = ""
        while not (line := self._line(deadline)).startswith("Done ("):
            if line.startswith(verification.PAPER_VERSION):
                self.build = line
        if not self.batch("list")[0].startswith("There are 0 of a max of 2 players online"):
            raise RuntimeError("Expected an empty two-player arena")
        if not self.build.startswith(BUILD):
            raise RuntimeError(f"Unexpected Paper version: {self.build}")
        self.batch(
            "difficulty peaceful", "gamerule doMobSpawning false", "time set noon", *rcon_director.arena_commands()
        )

    def _read(self):
        try:
            for raw in self.process.stdout:
                line = re.sub(r"\x1b\[[0-9;]*m", "", raw).strip()
                if " INFO]: " in line:
                    self.lines.put(line.split(" INFO]: ", 1)[1])
        finally:
            self.lines.put(None)

    def _line(self, deadline):
        try:
            line = self.lines.get(timeout=max(0, deadline - time.monotonic()))
        except queue.Empty as exc:
            raise TimeoutError("No Paper console response") from exc
        if line is None or self.process.poll() is not None:
            raise RuntimeError("Paper process exited")
        return line

    def batch(self, *commands):
        if any(not c or len(c.splitlines()) != 1 or "\n" in c or "\r" in c for c in commands):
            raise ValueError("Expected single console commands")
        # A leading fence drains unrelated logs. Delimit even commands with no output.
        fence = "minecraft:seed\n"
        self.process.stdin.write(fence + "".join(c.lstrip("/") + "\n" + fence for c in commands))
        self.process.stdin.flush()
        replies, lines = [], []
        deadline = time.monotonic() + 30
        while len(replies) <= len(commands):
            line = self._line(deadline)
            if line == "Seed: [42]":
                replies.append("\n".join(lines))
                lines = []
            else:
                lines.append(line)
        return replies[1:]


@contextmanager
def world(assets):
    assets = Path(assets).resolve()
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", int(ConsoleArena.port)))
    with tempfile.TemporaryDirectory(prefix="halo-paper-", dir="/tmp") as directory:
        root = Path(directory)
        (root / "cache").mkdir()
        for name, expected in (("paper.jar", PAPER), (MOJANG, VANILLA)):
            dest = root / name if name == "paper.jar" else root / "cache" / name
            shutil.copyfile(assets / name, dest)
            with dest.open("rb") as source:
                if hashlib.file_digest(source, "sha256").hexdigest() != expected:
                    raise RuntimeError(f"Wrong digest for {name}")
        (root / "server.properties").write_text(PROPERTIES)
        command = [
            str(assets / "java/bin/java"),
            "-Xms512M",
            "-Xmx2G",
            "-XX:ActiveProcessorCount=4",
            "-Dcom.mojang.eula.agree=true",
            "-Dterminal.jline=false",
            "-Dterminal.ansi=false",
            "-jar",
            "paper.jar",
            "--nogui",
        ]
        with subprocess.Popen(
            command,
            cwd=root,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            env={"HOME": directory, "PATH": os.environ["PATH"], "LANG": "en_US.UTF-8"},
            text=True,
        ) as proc:
            sys.stderr.write(f"Paper process {proc.pid} in {root}\n")
            try:
                yield ConsoleArena(proc)
                if proc.poll() is not None:
                    raise RuntimeError("Paper stopped before cleanup")
            finally:
                if proc.poll() is None:
                    try:
                        proc.stdin.write("stop\n")
                        proc.stdin.flush()
                        proc.wait(timeout=15)
                    except (BrokenPipeError, subprocess.TimeoutExpired):
                        proc.kill()
                        proc.wait()
