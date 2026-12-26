"""Checks that the benchmark can fail. Run: pytest -q"""
import numpy as np
from env import InsertionEnv
from policies import POLICIES, vision_only

def test_perfect_estimate_succeeds():
    for policy in POLICIES.values():
        env = InsertionEnv(); env.reset((0, 0), 0); policy(env)
        assert env.success()

def test_large_error_fails_without_search():
    env = InsertionEnv(); env.reset((0.003, 0.003), 0); vision_only(env)
    assert not env.success()

def test_doing_nothing_fails():
    env = InsertionEnv(); env.reset((0, 0), 0)
    for _ in range(100):
        env.step(0, 0, 0, 0)
    assert not env.success()

def test_same_seed_same_result():
    def final():
        env = InsertionEnv(); env.reset((0.0004, -0.0003), 0.01, seed=3); POLICIES["vision_force"](env)
        return env.data.qpos.copy()
    assert np.allclose(final(), final())
