from gymnasium.envs.registration import register

from arm_ai.envs.reach_env import ReachEnv

register(id="ArmReach-v0", entry_point="arm_ai.envs.reach_env:ReachEnv")

__all__ = ["ReachEnv"]
