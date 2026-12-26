# Design notes

## How this grew

I started by reproducing the deformable assembly example in KubeEdge Ianvs. Its success score didn't depend on what the robot did, so I ended up building a small test where it does.

| Step | What I did | What came out of it |
|---|---|---|
| 1 | Reproduced and audited the example | All 150 test images were also in training. The success rule tops out at 66.7% |
| 2 | Retrained the detector with separate test sets | mAP50-95 of 0.956 (random split) and 0.994 (time-ordered), within the same recordings |
| 3 | Wrote a CUDA kernel for two T4s | Matched NumPy on 50 boxes. Kernel time 1.79× and 1.71× faster on two GPUs in two runs |
| 4 | Built an insertion benchmark in MuJoCo | Searching helps a lot. Force did no better than blind search |

These steps measure different things, so the numbers shouldn't be compared with each other. The rest of this page is about step 4.

## Question

When the camera is slightly wrong about where the slot is, does force sensing help insert a RAM-like card?

## Setup

- Rigid card, 40 × 4 × 20 mm, with 0.3 mm clearance on each side
- Position control in x, y, z and yaw. No gravity, no tilt
- "Camera error" is random noise in x and y, plus 1° (sigma) of yaw whenever the position error isn't zero
- 200 trials per case, and every strategy faces the same errors
- A trial succeeds if the card is inside the slot, at least 3 mm deep, and contact force never passed 30 N

Success is read from the physics state, not from anything the strategy reports.

## Strategies

- `vision_only`: go to where the camera says and push down
- `blind_search`: spiral and wiggle without reading force
- `vision_force`: the same search, triggered and limited by the push force

`blind_search` is the control. Without it, I would have credited force for a gain that comes from searching.

## Results

| Position error (sigma) | vision_only | blind_search | vision_force |
|---|---|---|---|
| 0 mm | 100% | 100% | 100% |
| 0.25 mm | 21.0% | 88.5% | 90.0% |
| 0.5 mm | 7.0% | 77.0% | 73.0% |
| 1 mm | 0.5% | 52.0% | 53.5% |
| 2 mm | 0.5% | 38.0% | 37.0% |

Confidence intervals are in `results.csv`. The confidence intervals for the two search strategies overlap at every error level.

## What I take from it

- A small error is enough to break "look and push": 0.25 mm takes it from 100% to 21%.
- Searching recovers much of that.
- My force controller only looks at how hard it's pushing. That wasn't enough to beat searching blindly. It doesn't show that force is useless.

## Limits

- The controllers are hand-written and barely tuned
- There's no camera or detector here, only added noise
- Everything is rigid, so this says nothing about deformation yet
- No trial passed the force limit, so damage isn't really being tested
- Contact settings aren't calibrated against real hardware

## Next

1. Tune both search strategies on separate trials
2. Use the direction of the contact force to steer the search, then compare with `blind_search` again
3. Add tilt and a lower damage limit
4. Replace the noise with pose estimates from a detector
5. Try a learned policy, then a deformable part

## Running it

```bash
pip install -r requirements.txt
pytest -q
python evaluate.py
```

It runs on CPU and takes a few minutes.