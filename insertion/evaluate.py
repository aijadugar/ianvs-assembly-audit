import argparse, csv
from multiprocessing import Pool
import numpy as np
from env import InsertionEnv, FORCE_LIMIT
from policies import POLICIES

def wilson(k, n, z=1.96):
    p = k/n
    mid = (p + z*z/(2*n)) / (1 + z*z/n)
    half = z*np.sqrt(p*(1-p)/n + z*z/(4*n*n)) / (1 + z*z/n)
    return max(0.0, mid-half), min(1.0, mid+half)

def one(job):
    name, i, pos, yaw = job
    env = InsertionEnv()
    env.reset(pos, yaw, seed=i)
    POLICIES[name](env)
    return env.success(), env.peak_force > FORCE_LIMIT

def run(trials=200, seed=0, out="results.csv", sigmas=(0.0, 0.25, 0.5, 1.0, 2.0)):
    rows, pool = [], Pool()
    print(f"{'error (mm)':>10} {'policy':>13} {'success':>8} {'95% CI':>13} {'over force':>10}")
    for sigma in sigmas:
        rng = np.random.default_rng(seed)        # every policy faces the same errors
        errors = [(rng.normal(0, sigma/1000, 2), rng.normal(0, np.radians(1.0) if sigma else 0)) for _ in range(trials)]
        for name in POLICIES:
            res = pool.map(one, [(name, i, pos, yaw) for i, (pos, yaw) in enumerate(errors)])
            wins, damaged = sum(r[0] for r in res), sum(r[1] for r in res)
            lo, hi = wilson(wins, trials)
            print(f"{sigma:>10} {name:>13} {wins/trials:>8.1%} {lo:>6.1%}-{hi:<6.1%} {damaged/trials:>10.1%}")
            rows.append([sigma, name, trials, wins, lo, hi, damaged])
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["pos_error_sigma_mm", "policy", "trials", "successes", "ci_low", "ci_high", "over_force"])
        w.writerows(rows)

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--trials", type=int, default=200)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--sigmas", type=float, nargs="+", default=[0.0, 0.25, 0.5, 1.0, 2.0])
    p.add_argument("--out", default="results.csv")
    a = p.parse_args()
    run(a.trials, a.seed, a.out, a.sigmas)
