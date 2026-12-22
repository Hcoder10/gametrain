"""Simulated Minecraft players to fight: vanilla movement and combat rules, with a skill dial.

A player here is what a robot meets on a server: a 0.6 x 1.8-block body that walks 4.3 blocks/s, sprints 5.6,
jumps 1.25 blocks, hits from 3 blocks away, and whose sword does full damage only after its cooldown. Skill sets
how well it uses that: reaction time, aim, strafing, spacing, critical hits, sprint-reset combos.

Numbers are vanilla Java-edition values in blocks, ticks and half-hearts. `PlayerBot.step` is the scripted
opponent; real players' recorded fights can later replace `decide` with a learned policy.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

TICK = 0.05  # s
WALK, SPRINT = 4.317, 5.612  # blocks/s
JUMP_V = 0.42 * 20  # blocks/s
GRAVITY = 0.08 * 400  # blocks/s^2 (0.08 per tick per tick), with 0.98 drag per tick
REACH = 3.0  # blocks, survival
WIDTH, HEIGHT = 0.6, 1.8
HEALTH = 20.0
KNOCKBACK = 0.4 * 20  # blocks/s horizontal, 0.4 blocks/tick
SPRINT_KNOCKBACK = 1.0 * 20 * 0.5  # extra when the attacker is sprinting

# weapon -> (damage in half-hearts, attacks per second)
WEAPONS = {"fist": (1, 4.0), "wooden_sword": (4, 1.6), "stone_sword": (5, 1.6), "iron_sword": (6, 1.6),
           "diamond_sword": (7, 1.6), "netherite_sword": (8, 1.6), "iron_axe": (9, 0.9), "diamond_axe": (9, 1.0)}


def attack_damage(weapon: str, cooldown_fraction: float, critical: bool = False) -> float:
    """Vanilla damage: scales with (0.2 + f^2 * 0.8) of the cooldown charged; a falling full-charge hit crits x1.5."""
    base = WEAPONS[weapon][0]
    f = float(np.clip(cooldown_fraction, 0.0, 1.0))
    dmg = base * (0.2 + f * f * 0.8)
    return dmg * 1.5 if critical and f > 0.9 else dmg


@dataclass
class Skill:
    """0 = someone who just opened the game; 1 = a practised PvP player."""
    level: float

    @property
    def reaction_ticks(self) -> int:  # delay before it responds to what the robot does
        return int(round(8 - 6 * self.level))  # 400 ms down to 100 ms

    @property
    def aim_error(self) -> float:  # radians of yaw error when swinging
        return 0.35 * (1 - self.level) + 0.03

    @property
    def waits_for_cooldown(self) -> float:  # chance it holds a swing until fully charged (beginners spam)
        return 0.2 + 0.8 * self.level

    @property
    def strafes(self) -> bool:
        return self.level > 0.3

    @property
    def crits(self) -> bool:
        return self.level > 0.5

    @property
    def sprint_resets(self) -> bool:  # "w-tapping": re-sprint between hits for full knockback every time
        return self.level > 0.7


class PlayerBot:
    """One simulated player on flat-ish ground. Positions are (x, z) in blocks plus height y; yaw 0 faces +x."""

    def __init__(self, skill: float, weapon: str = "iron_sword", pos=(0.0, 0.0, 0.0), seed: int = 0):
        self.skill, self.weapon = Skill(float(np.clip(skill, 0, 1))), weapon
        self.rng = np.random.default_rng(seed)
        self.pos = np.array(pos, dtype=float)  # x, y (up), z
        self.vel = np.zeros(3)
        self.yaw, self.health = 0.0, HEALTH
        self.ticks_since_attack = 100
        self.on_ground, self.sprinting = True, False
        self.strafe_dir, self.strafe_ticks = 1.0, 0
        self.seen = []  # delayed view of the target (reaction time)
        self.hurt_ticks = 0

    @property
    def cooldown(self) -> float:
        return min(1.0, self.ticks_since_attack * TICK * WEAPONS[self.weapon][1])

    def hurt(self, damage: float, from_xz, knockback: float = KNOCKBACK) -> None:
        if self.hurt_ticks > 0:  # vanilla: half a second of invulnerability after a hit
            return
        self.health -= damage
        away = self.pos[[0, 2]] - np.asarray(from_xz, dtype=float)
        n = np.linalg.norm(away)
        if n > 1e-6:
            self.vel[[0, 2]] = away / n * knockback
            self.vel[1] = 0.4 * 20 if self.on_ground else self.vel[1]
            self.on_ground = False
        self.hurt_ticks = 10

    def step(self, target_xyz, ground_y: float = 0.0) -> dict | None:
        """Advance one game tick toward/around the target. Returns a hit event if it landed a swing:
        {'damage', 'knockback', 'dir' (unit x, z), 'critical'}."""
        self.seen.append(np.asarray(target_xyz, dtype=float))
        view = self.seen[max(0, len(self.seen) - 1 - self.skill.reaction_ticks)]
        self.seen = self.seen[-20:]
        self.ticks_since_attack += 1
        self.hurt_ticks = max(0, self.hurt_ticks - 1)
        to = view[[0, 2]] - self.pos[[0, 2]]
        dist = float(np.linalg.norm(to))
        fwd = to / dist if dist > 1e-6 else np.array([1.0, 0.0])
        self.yaw = math.atan2(fwd[1], fwd[0])
        side = np.array([-fwd[1], fwd[0]])

        # spacing: close in to just inside reach; good players hover at the edge and circle
        want = REACH - 0.4
        move = np.zeros(2)
        if dist > want + 0.3:
            move += fwd
            self.sprinting = True
        elif dist < want - 0.8 and self.skill.level > 0.4:
            move -= fwd
            self.sprinting = False
        if self.skill.strafes and dist < REACH + 2:
            self.strafe_ticks -= 1
            if self.strafe_ticks <= 0:
                self.strafe_dir = float(self.rng.choice([-1.0, 1.0]))
                self.strafe_ticks = int(self.rng.integers(6, 20))
            move += 0.8 * self.strafe_dir * side
        n = np.linalg.norm(move)
        speed = SPRINT if self.sprinting else WALK
        if self.on_ground and self.hurt_ticks == 0:
            self.vel[[0, 2]] = move / n * speed if n > 1e-6 else 0.0

        # swing
        hit = None
        ready = self.cooldown >= 1.0 or self.rng.random() > self.skill.waits_for_cooldown
        true_to = np.asarray(target_xyz, dtype=float)[[0, 2]] - self.pos[[0, 2]]
        true_dist = float(np.linalg.norm(true_to))
        if ready and dist <= REACH and self.ticks_since_attack >= 2:
            if self.skill.crits and self.on_ground and self.cooldown >= 1.0 and self.rng.random() < 0.5:
                self.vel[1], self.on_ground = JUMP_V, False  # jump now, swing on the way down
            elif self.skill.crits and not self.on_ground and self.vel[1] >= 0:
                pass  # still rising: hold the swing until it is falling, for the critical hit
            else:
                aim = self.rng.normal(0, self.skill.aim_error)
                on_target = true_dist <= REACH and abs(aim) < math.atan2(WIDTH / 2 + 0.15, max(true_dist, 0.3))
                crit = (not self.on_ground) and self.vel[1] < 0
                if on_target:
                    kb = KNOCKBACK + (SPRINT_KNOCKBACK if self.sprinting else 0.0)
                    hit = dict(damage=attack_damage(self.weapon, self.cooldown, crit), knockback=kb,
                               dir=tuple(true_to / max(true_dist, 1e-6)), critical=bool(crit and self.cooldown > 0.9))
                    self.sprinting = self.skill.sprint_resets  # a hit ends the sprint unless it re-sprints
                self.ticks_since_attack = 0

        # integrate (vanilla-like gravity, ground at ground_y)
        if not self.on_ground:
            self.vel[1] = (self.vel[1] - GRAVITY * TICK) * 0.98
        self.pos += self.vel * TICK
        if self.pos[1] <= ground_y:
            self.pos[1], self.vel[1], self.on_ground = ground_y, 0.0, True
        return hit
