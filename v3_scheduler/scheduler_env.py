#!/usr/bin/env python3
"""
v3: High-Level Multi-Object Conveyor Scheduling Environment (7-DoF UR10e + 2m Rail + 4-Bin Toolkit).

Models the exact IFARLAB cell geometry and timing:
  - Conveyor length      : y in [0.0, 1.90] m (objects fall off / missed if y > 1.90 m)
  - 7-DoF rail window    : y in [0.10, 1.85] m (6-DoF locked baseline: [0.65, 1.35] m)
  - 4-compartment bins   : y = [0.35, 0.85, 1.35, 1.80] m
  - Variable belt speed  : v_belt in [0.14, 0.28] m/s (changes dynamically mid-episode)
  - Observation (27-D)   : [y_rail_norm, v_belt_norm, 5 * (exists, y_norm, t_left_norm, bin_y_norm, catchable)]
  - Action (Discrete 6)  : 0..4 = pick slot i, 5 = wait 0.3s
"""
import math
import numpy as np


MAX_SLOTS = 5
BELT_END_Y = 1.90
BIN_POSITIONS_Y = np.array([0.35, 0.85, 1.35, 1.80], dtype=np.float32)


class ConveyorSchedulingEnv:
    def __init__(
        self,
        rail_min_y: float = 0.10,
        rail_max_y: float = 1.85,
        v_rail: float = 0.55,
        t_grasp: float = 1.05,
        t_place: float = 0.90,
        episode_objects: int = 40,
        seed: int | None = None,
    ):
        self.rail_min_y = rail_min_y
        self.rail_max_y = rail_max_y
        self.v_rail = v_rail
        self.t_grasp = t_grasp
        self.t_place = t_place
        self.episode_objects = episode_objects
        self.rng = np.random.default_rng(seed)

        self.obs_dim = 2 + MAX_SLOTS * 5  # 27
        self.act_dim = MAX_SLOTS + 1      # 6 (0..4 pick slot, 5 wait)
        self.reset()

    def reset(self, seed: int | None = None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.t = 0.0
        self.y_rail = float(np.clip(1.0, self.rail_min_y, self.rail_max_y))
        self.v_belt = float(self.rng.uniform(0.20, 0.34))
        self.next_speed_t = float(self.rng.uniform(3.0, 6.0))
        self.objects = []  # list of dicts: {"y": float, "bin": int}
        self.spawned = 0
        self.picked = 0
        self.missed = 0
        self.total_rail_travel = 0.0
        self.next_spawn_t = 0.0

        # Pre-populate 2 initial objects on the belt
        self._spawn_if_needed()
        self._advance_belt(1.4)
        self._spawn_if_needed()
        return self._get_obs()

    def _spawn_if_needed(self):
        while self.spawned < self.episode_objects and self.t >= self.next_spawn_t:
            if len(self.objects) < MAX_SLOTS:
                bin_id = int(self.rng.integers(0, 4))
                self.objects.append({"y": 0.02, "bin": bin_id})
                self.spawned += 1
            # High-throughput bursty industrial arrival (creates genuine multi-object scheduling!)
            if self.rng.random() < 0.35:
                gap = float(self.rng.uniform(0.65, 1.15))  # tight burst
            else:
                gap = float(self.rng.uniform(1.40, 2.60))
            self.next_spawn_t = self.t + gap

    def _advance_belt(self, dt: float) -> int:
        """Advance time by dt, move all objects, update variable speed, count misses."""
        self.t += dt
        if self.t >= self.next_speed_t:
            self.v_belt = float(self.rng.uniform(0.18, 0.36))
            self.next_speed_t = self.t + float(self.rng.uniform(3.0, 6.0))

        newly_missed = 0
        kept = []
        for obj in self.objects:
            obj["y"] += self.v_belt * dt
            if obj["y"] > BELT_END_Y:
                newly_missed += 1
                self.missed += 1
            else:
                kept.append(obj)
        self.objects = kept
        self._spawn_if_needed()
        return newly_missed

    def _compute_intercept(self, obj_y: float) -> tuple[bool, float, float]:
        """
        Compute if robot at self.y_rail can intercept object at obj_y moving at +v_belt.
        Returns (catchable, t_intercept, y_intercept).
        """
        # Solve |y_rail - (obj_y + v_belt * t)| = v_rail * t  for t >= 0
        if obj_y >= self.y_rail:
            # Chasing forward along +Y
            denom = self.v_rail - self.v_belt
            if denom <= 1e-4:
                return False, 99.0, 99.0
            t_move = (obj_y - self.y_rail) / denom
        else:
            # Meeting head-on (object approaching robot)
            t_move = (self.y_rail - obj_y) / (self.v_rail + self.v_belt)

        t_int = max(0.25, t_move)  # minimum arm approach time
        y_int = obj_y + self.v_belt * t_int
        # Check if intercept is within reachable rail window (including grasp time)
        y_after_grasp = y_int + self.v_belt * (self.t_grasp * 0.5)
        catchable = (self.rail_min_y <= y_int <= self.rail_max_y) and (y_after_grasp <= BELT_END_Y)
        return catchable, t_int, y_int

    def _get_obs(self) -> np.ndarray:
        # Sort objects by y descending (slot 0 = closest to falling off)
        self.objects.sort(key=lambda o: o["y"], reverse=True)
        obs = np.zeros(self.obs_dim, dtype=np.float32)
        obs[0] = self.y_rail / BELT_END_Y
        obs[1] = self.v_belt / 0.30

        for i in range(MAX_SLOTS):
            base = 2 + i * 5
            if i < len(self.objects):
                o = self.objects[i]
                catchable, _, _ = self._compute_intercept(o["y"])
                t_left = max(0.0, (BELT_END_Y - o["y"]) / max(self.v_belt, 1e-3))
                obs[base + 0] = 1.0
                obs[base + 1] = o["y"] / BELT_END_Y
                obs[base + 2] = min(t_left / 12.0, 1.0)
                obs[base + 3] = BIN_POSITIONS_Y[o["bin"]] / BELT_END_Y
                obs[base + 4] = 1.0 if catchable else 0.0
        return obs

    def step(self, action: int):
        reward = 0.0

        # Wait action or invalid slot
        if action >= len(self.objects):
            misses = self._advance_belt(0.35)
            reward -= 0.05  # tiny idle cost
            reward -= 2.0 * misses
        else:
            obj = self.objects[action]
            catchable, t_int, y_int = self._compute_intercept(obj["y"])
            if not catchable:
                # Attempted an uncatchable object: small wasted time penalty
                misses = self._advance_belt(0.35)
                reward -= 0.35
                reward -= 2.0 * misses
            else:
                # Valid dynamic intercept + place into target bin!
                self.objects.pop(action)
                bin_y = float(BIN_POSITIONS_Y[obj["bin"]])
                t_to_bin = abs(bin_y - y_int) / self.v_rail
                cycle_dt = t_int + self.t_grasp + t_to_bin + self.t_place

                travel = abs(y_int - self.y_rail) + abs(bin_y - y_int)
                self.total_rail_travel += travel
                self.y_rail = float(np.clip(bin_y, self.rail_min_y, self.rail_max_y))
                self.picked += 1

                misses = self._advance_belt(cycle_dt)
                reward += 2.0                # picked & sorted!
                reward -= 0.15 * travel      # prefer shorter rail travel
                reward -= 2.0 * misses       # penalize any missed objects during cycle

        done = (self.spawned >= self.episode_objects) and (len(self.objects) == 0)
        info = {
            "picked": self.picked,
            "missed": self.missed,
            "t": self.t,
            "travel": self.total_rail_travel,
        }
        return self._get_obs(), float(reward), done, info
