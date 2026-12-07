"""Paths to the scene in RL-Assets-2026, the source of the hand model."""

import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]
ASSETS = ROOT / "RL-Assets-2026"
WORLD_PATH = ASSETS / "world.xml"  # hand on the floor, with the "home" standing keyframe
HAND_PATH = ASSETS / "amazing_hand.xml"  # the hand alone
HAND_BODY = "r_wrist_interface"
HAND_JOINT = "root"  # the hand's free joint
HOME_KEY = "home"
MJX_WORLD_PATH = ASSETS / "world_mjx.xml"  # world.xml with the MJX fix; use for training
