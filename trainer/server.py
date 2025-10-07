#!/usr/bin/env python3
"""
Production-ready-ish WebSocket bridge with a background Trainer.
Key changes:
- Dynamic obs_dim derived from first action request (vision-based obs).
- Trainer class manages buffers and updates outside the network I/O path.
"""
import asyncio
import json
import math
import os
import random
import threading
from datetime import datetime
from typing import Any, Dict, List, Tuple

import numpy as np
import websockets

try:
    import torch
    from ppo import PPOAgent, PPOConfig
except Exception:
    torch = None
    PPOAgent = None
    PPOConfig = None



class Trainer:
    def __init__(self, batch_target: int = 2048) -> None:
        self.cfg: PPOConfig | None = None
        self.batch_target = batch_target
        self.roles = ("seeker", "hider")
        self.gamma = 0.99
        self.lam = 0.95
        self.policies: Dict[str, PPOAgent] = {}
        self.buffers: Dict[str, Dict[str, List[Any]]] = {role: self._make_buffer() for role in self.roles}
        self.act_cache: Dict[str, Dict[str, Any]] = {}
        self.updates_done: Dict[str, int] = {role: 0 for role in self.roles}
        self.global_updates = 0
        self.current_ep_rewards: List[float] = []
        self.current_ep_rewards_by_role: Dict[str, List[float]] = {role: [] for role in self.roles}
        self.episodes_logged = 0
        self.log_dir = os.path.join(os.path.dirname(__file__), "logs")
        os.makedirs(self.log_dir, exist_ok=True)
        self.checkpoint_dir = os.path.join(self.log_dir, "checkpoints")
        os.makedirs(self.checkpoint_dir, exist_ok=True)
        self.max_checkpoints = int(os.environ.get("PPO_MAX_CHECKPOINTS", "8"))
        disable_env = os.environ.get("DISABLE_TRAINING", "0").lower()
        self.disable_training = disable_env in ("1", "true", "yes")
        self.metrics_csv = os.path.join(self.log_dir, "metrics.csv")
        self.metrics_columns = [
            "episode",
            "role",
            "reward_mean",
            "reward_sum",
            "steps",
            "updates",
            "advantage_mean",
            "advantage_std",
            "policy_loss",
            "value_loss",
        ]
        self._prepare_metrics_csv()
        try:
            from torch.utils.tensorboard import SummaryWriter  # type: ignore
            self.writer = SummaryWriter(self.log_dir)
        except Exception:
            self.writer = None
        self.lock = threading.Lock()
        self.last_metrics: Dict[str, Dict[str, float]] = {
            role: {"adv_mean": 0.0, "adv_std": 0.0, "policy_loss": 0.0, "value_loss": 0.0}
            for role in self.roles
        }
        self.last_adv_mean = 0.0
        self.last_adv_std = 0.0
        self.last_policy_loss = 0.0
        self.last_value_loss = 0.0

    def _make_buffer(self) -> Dict[str, List[Any]]:
        return {
            "obs": [],
            "act": [],
            "rew": [],
            "done": [],
            "logp": [],
            "val": [],
            "next_val": [],
        }

    def ensure_policy(self, obs_dim: int, act_dim: int = 3) -> None:
        if torch is None or PPOConfig is None or PPOAgent is None:
            return
        if self.cfg is not None and (self.cfg.obs_dim != obs_dim or self.cfg.act_dim != act_dim):
            print(
                "Observation/action space changed from"
                f" ({self.cfg.obs_dim}, {self.cfg.act_dim}) to ({obs_dim}, {act_dim});"
                " reinitialising policies"
            )
            self.cfg = None
            self.policies = {}
            self.buffers = {role: self._make_buffer() for role in self.roles}
            self.act_cache.clear()
            self.updates_done = {role: 0 for role in self.roles}
            self.last_metrics = {
                role: {"adv_mean": 0.0, "adv_std": 0.0, "policy_loss": 0.0, "value_loss": 0.0}
                for role in self.roles
            }
        if self.cfg is not None and self.policies:
            return
        self.cfg = PPOConfig(obs_dim=obs_dim, act_dim=act_dim)
        self.policies = {role: PPOAgent(self.cfg) for role in self.roles}
        if os.environ.get("DISABLE_POLICY_LOAD", "0").lower() in ("1", "true", "yes"):
            return
        base_dir = os.path.dirname(__file__)
        legacy_path = os.path.join(base_dir, "policy.pt")
        for role in self.roles:
            path = os.path.join(base_dir, f"policy_{role}.pt")
            try:
                if os.path.exists(path):
                    self.policies[role].load_policy(path)
                    print(f"Loaded {path} for {role}")
                elif os.path.exists(legacy_path) and role == "seeker":
                    self.policies[role].load_policy(legacy_path)
                    print("Loaded legacy policy.pt for seeker")
            except Exception as exc:
                print(f"Policy load failed for {role}:", exc)

    def act(self, obs: List[float]) -> List[float]:
        action, _, _ = self.act_with_cache("__single__", obs)
        return action

    def act_with_cache(self, agent_name: str, obs: List[float]) -> Tuple[List[float], float, float]:
        self.ensure_policy(len(obs))
        role = self._role_from_obs(obs)
        if role not in self.policies:
            return [random.uniform(-1, 1), random.uniform(-1, 1), 0.0], 0.0, 0.0
        action_np, logp, value = self.policies[role].act(np.array(obs, dtype=np.float32))
        action = [float(action_np[0]), float(action_np[1]), float(action_np[2] if action_np.size > 2 else 0.0)]
        cache_key = agent_name or "__single__"
        self.act_cache[cache_key] = {"logp": logp, "value": value, "role": role}
        return action, logp, value

    def add_transition(self, obs: List[float], act: List[float], rew: float, done: bool) -> None:
        role = self._role_from_obs(obs)
        self._store_transition(role, obs, act, rew, done, next_obs=None, agent_name=None)

    def add_transition_batch(self, transitions: List[Dict[str, Any]]) -> None:
        for tr in transitions:
            try:
                obs = tr.get("obs")
                action = tr.get("action")
                reward = float(tr.get("reward", 0.0))
                done = bool(tr.get("done", False))
                next_obs = tr.get("next_obs")
                agent_name = ""
                info = tr.get("info")
                if isinstance(info, dict):
                    agent_name = str(info.get("agent", ""))
                if isinstance(obs, list) and isinstance(action, list):
                    role = self._role_from_obs(obs)
                    self._store_transition(role, obs, action, reward, done, next_obs, agent_name)
            except Exception:
                continue

    def maybe_update(self) -> None:
        if not self.policies:
            return
        if self.disable_training:
            return
        updates: List[Tuple[str, Dict[str, float]]] = []
        total_samples = 0
        with self.lock:
            snapshot = {role: {k: v[:] for k, v in buf.items()} for role, buf in self.buffers.items()}
            for buf in self.buffers.values():
                for key in buf.keys():
                    buf[key].clear()
        for role, data in snapshot.items():
            if len(data["obs"]) < self.batch_target:
                with self.lock:
                    for key, values in data.items():
                        self.buffers[role][key].extend(values)
                continue
            info = self._update_role(role, data)
            if info.get("rolled_back"):
                with self.lock:
                    for key, values in data.items():
                        self.buffers[role][key].extend(values)
                continue
            updates.append((role, info))
            total_samples += info.get("batch_size", 0)
        if not updates:
            return
        self.global_updates += 1
        if total_samples > 0:
            self.last_adv_mean = sum(i[1]["adv_mean"] * i[1]["batch_size"] for i in updates) / total_samples
            self.last_adv_std = sum(i[1]["adv_std"] * i[1]["batch_size"] for i in updates) / total_samples
            self.last_policy_loss = sum(i[1]["policy_loss"] * i[1]["batch_size"] for i in updates) / total_samples
            self.last_value_loss = sum(i[1]["value_loss"] * i[1]["batch_size"] for i in updates) / total_samples
        for role, info in updates:
            self.last_metrics[role] = info
            self.updates_done[role] += 1
            self._save_checkpoint(role)
            if role == "seeker":
                self._save_legacy_policy()
            if self.writer is not None:
                step = self.updates_done[role]
                self.writer.add_scalar(f"{role}/updates", step, self.global_updates)
                self.writer.add_scalar(f"{role}/policy_loss", info["policy_loss"], step)
                self.writer.add_scalar(f"{role}/value_loss", info["value_loss"], step)
                self.writer.add_scalar(f"{role}/entropy", info["entropy"], step)

    def log_episode(self) -> None:
        if all(len(rews) == 0 for rews in self.current_ep_rewards_by_role.values()):
            return
        self.episodes_logged += 1
        episode_id = self.episodes_logged
        with open(self.metrics_csv, "a") as f:
            for role in self.roles:
                rewards = self.current_ep_rewards_by_role.get(role, [])
                if len(rewards) == 0:
                    continue
                ep_sum = float(np.sum(rewards))
                ep_mean = float(np.mean(rewards))
                ep_steps = int(len(rewards))
                updates_role = int(self.updates_done.get(role, 0))
                metrics = self.last_metrics.get(role, {})
                adv_mean = float(metrics.get("adv_mean", 0.0))
                adv_std = float(metrics.get("adv_std", 0.0))
                policy_loss = float(metrics.get("policy_loss", 0.0))
                value_loss = float(metrics.get("value_loss", 0.0))
                f.write(
                    ",".join(
                        [
                            str(episode_id),
                            role,
                            f"{ep_mean}",
                            f"{ep_sum}",
                            f"{ep_steps}",
                            f"{updates_role}",
                            f"{adv_mean}",
                            f"{adv_std}",
                            f"{policy_loss}",
                            f"{value_loss}",
                        ]
                    )
                    + "\n"
                )
                if self.writer is not None:
                    self.writer.add_scalar(f"{role}/episode_reward_mean", ep_mean, episode_id)
                    self.writer.add_scalar(f"{role}/episode_reward_sum", ep_sum, episode_id)
                    self.writer.add_scalar(f"{role}/episode_steps", ep_steps, episode_id)
        self.current_ep_rewards = []
        for role in self.roles:
            self.current_ep_rewards_by_role[role] = []
        self.act_cache.clear()

    def _prepare_metrics_csv(self) -> None:
        header = ",".join(self.metrics_columns)
        if not os.path.exists(self.metrics_csv):
            with open(self.metrics_csv, "w") as f:
                f.write(header + "\n")
            return
        try:
            with open(self.metrics_csv, "r") as f:
                existing = f.readline().strip()
        except Exception:
            existing = ""
        if existing != header:
            backup = self.metrics_csv + ".legacy"
            try:
                os.replace(self.metrics_csv, backup)
                print(f"Metrics header changed; moved legacy log to {backup}")
            except Exception:
                pass
            with open(self.metrics_csv, "w") as f:
                f.write(header + "\n")

    def _store_transition(
        self,
        role: str,
        obs: List[float],
        act: List[float],
        rew: float,
        done: bool,
        next_obs: Any,
        agent_name: Any,
    ) -> None:
        cache = self._pull_cached_act(str(agent_name) if agent_name else "")
        if cache is not None:
            logp = cache.get("logp", 0.0)
            value = cache.get("value", 0.0)
        else:
            logp, value = self._evaluate_offline(role, obs, act)
        next_value = 0.0
        if not done and isinstance(next_obs, list) and role in self.policies:
            next_value = self.policies[role].value(np.array(next_obs, dtype=np.float32))
        with self.lock:
            buf = self.buffers.setdefault(role, self._make_buffer())
            buf["obs"].append(list(obs))
            buf["act"].append([float(act[0]), float(act[1]), float(act[2] if len(act) > 2 else 0.0)])
            buf["rew"].append(float(rew))
            buf["done"].append(bool(done))
            buf["logp"].append(float(logp))
            buf["val"].append(float(value))
            buf["next_val"].append(float(0.0 if done else next_value))
            self.current_ep_rewards.append(float(rew))
            self.current_ep_rewards_by_role.setdefault(role, []).append(float(rew))
        if done:
            if agent_name:
                self.act_cache.pop(str(agent_name), None)
            self.log_episode()

    def _pull_cached_act(self, agent_name: str) -> Dict[str, Any] | None:
        key = agent_name or "__single__"
        return self.act_cache.pop(key, None)

    def _evaluate_offline(self, role: str, obs: List[float], act: List[float]) -> Tuple[float, float]:
        if role not in self.policies:
            return 0.0, 0.0
        obs_tensor = torch.as_tensor(np.array(obs, dtype=np.float32)).unsqueeze(0)
        act_tensor = torch.as_tensor(np.array(act, dtype=np.float32)).unsqueeze(0)
        logp, _, value = self.policies[role].evaluate_actions(obs_tensor, act_tensor)
        return float(logp.item()), float(value.item())

    def _role_from_obs(self, obs: List[float]) -> str:
        if len(obs) > 8 and float(obs[8]) >= 0.5:
            return "seeker"
        return "hider"

    def _snapshot_policy(self, role: str) -> Dict[str, Dict[str, torch.Tensor]]:
        policy = self.policies[role]
        return {
            "pi": {k: v.clone() for k, v in policy.pi.state_dict().items()},
            "vf": {k: v.clone() for k, v in policy.vf.state_dict().items()},
        }

    def _restore_policy(self, role: str, snapshot: Dict[str, Dict[str, torch.Tensor]]) -> None:
        policy = self.policies[role]
        policy.pi.load_state_dict(snapshot["pi"])
        policy.vf.load_state_dict(snapshot["vf"])

    def _checkpoint_path(self, role: str, step: int | None = None) -> str:
        suffix = f"{step:05d}" if step is not None else datetime.now().strftime("%Y%m%d_%H%M%S")
        return os.path.join(self.checkpoint_dir, f"{role}_{suffix}.pt")

    def _save_checkpoint(self, role: str) -> None:
        step = self.updates_done[role]
        path = self._checkpoint_path(role, step)
        try:
            self.policies[role].save_policy(path)
            base_dir = os.path.dirname(__file__)
            latest_path = os.path.join(base_dir, f"policy_{role}.pt")
            self.policies[role].save_policy(latest_path)
            self._trim_checkpoints(role)
        except Exception as exc:
            print(f"Checkpoint save failed for {role}:", exc)

    def _trim_checkpoints(self, role: str) -> None:
        if self.max_checkpoints <= 0:
            return
        files = sorted(
            [p for p in os.listdir(self.checkpoint_dir) if p.startswith(f"{role}_")],
            key=lambda name: os.path.getmtime(os.path.join(self.checkpoint_dir, name)),
        )
        while len(files) > self.max_checkpoints:
            old = files.pop(0)
            try:
                os.remove(os.path.join(self.checkpoint_dir, old))
            except OSError:
                pass

    def _save_legacy_policy(self) -> None:
        base_dir = os.path.dirname(__file__)
        legacy_path = os.path.join(base_dir, "policy.pt")
        try:
            self.policies["seeker"].save_policy(legacy_path)
        except Exception as exc:
            print("Failed to update legacy policy.pt:", exc)

    def _update_role(self, role: str, data: Dict[str, List[Any]]) -> Dict[str, float]:
        obs = np.array(data["obs"], dtype=np.float32)
        act = np.array(data["act"], dtype=np.float32)
        rew = np.array(data["rew"], dtype=np.float32)
        done = np.array(data["done"], dtype=np.bool_)
        logp_old = np.array(data["logp"], dtype=np.float32)
        values = np.array(data["val"], dtype=np.float32)
        next_values = np.array(data["next_val"], dtype=np.float32)
        adv = np.zeros_like(rew)
        gae = 0.0
        for t in reversed(range(len(rew))):
            mask = 0.0 if done[t] else 1.0
            delta = rew[t] + self.gamma * next_values[t] * mask - values[t]
            gae = delta + self.gamma * self.lam * mask * gae
            adv[t] = gae
        returns = adv + values
        adv_std = np.std(adv)
        advantages = adv.copy()
        if adv_std > 1e-6:
            advantages = (advantages - np.mean(advantages)) / (adv_std + 1e-8)
        snapshot = self._snapshot_policy(role)
        try:
            metrics = self.policies[role].update(obs, act, logp_old, returns, advantages)
        except Exception as exc:
            print(f"Update failed for {role}:", exc)
            self._restore_policy(role, snapshot)
            metrics = {"policy_loss": 0.0, "value_loss": 0.0, "entropy": 0.0, "approx_kl": 0.0, "rolled_back": True, "batch_size": 0}
            metrics.update({"adv_mean": float(np.mean(adv)), "adv_std": float(np.std(adv))})
            return metrics
        metrics.update({
            "adv_mean": float(np.mean(adv)),
            "adv_std": float(np.std(adv)),
            "batch_size": len(rew),
        })
        if (
            math.isnan(metrics["policy_loss"])
            or math.isnan(metrics["value_loss"])
            or math.isinf(metrics["policy_loss"])
            or math.isinf(metrics["value_loss"])
            or abs(metrics.get("approx_kl", 0.0)) > self.cfg.target_kl * 5.0
        ):
            self._restore_policy(role, snapshot)
            metrics["rolled_back"] = True
            metrics["batch_size"] = 0
            return metrics
        metrics["rolled_back"] = False
        return metrics
trainer = Trainer()


async def handle(ws: websockets.WebSocketServerProtocol):
    async for msg in ws:
        try:
            data = json.loads(msg)
        except json.JSONDecodeError:
            continue
        typ = data.get("type")
        if typ == "act":
            obs = data.get("obs")
            if not isinstance(obs, list):
                await ws.send(json.dumps({
                    "type": "action",
                    "action": [0.0, 0.0, 0.0],
                    "info": {"error": "invalid_obs"}
                }))
                continue
            action, _, _ = trainer.act_with_cache("__single__", obs)
            await ws.send(json.dumps({
                "type": "action",
                "action": action,
                "info": {}
            }))
        elif typ == "act_batch":
            obs_dict = data.get("obs", {})
            actions: Dict[str, List[float]] = {}
            for name, arr in obs_dict.items():
                if not isinstance(arr, list):
                    continue
                action, _, _ = trainer.act_with_cache(name, arr)
                actions[name] = action
            await ws.send(json.dumps({
                "type": "action_batch",
                "actions": actions,
                "info": {}
            }))
        elif typ == "transition":
            obs = data.get("obs")
            action = data.get("action")
            reward = float(data.get("reward", 0.0))
            done = bool(data.get("done", False))
            next_obs = data.get("next_obs")
            info = data.get("info")
            agent_name = ""
            if isinstance(info, dict):
                agent_name = str(info.get("agent", ""))
            if isinstance(obs, list) and isinstance(action, list):
                trainer._store_transition(trainer._role_from_obs(obs), obs, action, reward, done, next_obs, agent_name)
                trainer.maybe_update()
        elif typ == "transition_batch":
            transitions = data.get("transitions", [])
            if isinstance(transitions, list):
                trainer.add_transition_batch(transitions)
                trainer.maybe_update()
        else:
            await ws.send(json.dumps({"type": "echo", "recv": data}))


async def main(host: str = "127.0.0.1", port: int = 8765):
    async with websockets.serve(handle, host, port):
        print(f"WebSocket bridge listening on ws://{host}:{port}")
        await asyncio.Future()


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass
