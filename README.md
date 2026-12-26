# Reproducing and auditing the Ianvs deformable assembly benchmark

I set out to reproduce the [deformable component manipulation example](https://github.com/kubeedge/ianvs/tree/main/examples/industrialEI/single_task_learning_bench/deformable_component_manipulation) in KubeEdge Ianvs, check what it measures, and see what could be done better. The example was contributed by [RONAK-AI647](https://github.com/RONAK-AI647) ([proposal #261](https://github.com/kubeedge/ianvs/pull/261), [implementation #292](https://github.com/kubeedge/ianvs/pull/292)).

All results come from Ianvs commit `f8668c3` on a Kaggle notebook with two Tesla T4s.

## The notebooks

I built this up over three runs.

| Notebook | What it covers | What was new |
|---|---|---|
| [`01_baseline_audit`](notebooks/01_baseline_audit.ipynb) | Baseline, audit checks, detector | Found the train/test overlap and the 66.7% success limit. Detector reached 0.956 / 0.994 mAP50-95 |
| [`02_multi_gpu_kernel`](notebooks/02_multi_gpu_kernel.ipynb) | Everything in 01, plus a CUDA kernel | 3,574 boxes on real depth, 1.79× faster kernel on two GPUs |
| [`03_full_pipeline`](notebooks/03_full_pipeline.ipynb) | Everything in 02, tidied | Kernel written out as its own `.cu` file at the top. 1.71× this run |

The baseline, audit and detector results came out the same in all three. What grew between runs is the scope, not the scores. The gap between 1.79× and 1.71× is run-to-run timing.

The kernel source is in [`kernels/box_plane_rms.cu`](kernels/box_plane_rms.cu).

## Running it

1. Upload `03_full_pipeline.ipynb` to Kaggle Notebook.
2. Choose **GPU T4 x2** and internet on.
3. Add the dataset `kubeedgeianvs/deformable-assembly-dataset`.
4. Run all cells.

The notebook builds its own Python 3.9 environment, because the example's pinned PyTorch doesn't install on Kaggle's default Python. To get the baseline running on a GPU, I changed one line (the device default was `cpu`) and tidied the paths in the dataset index files.

## Results

### His baseline, reproduced

| Metric | Reported by the benchmark |
|---|---|
| Overall accuracy | 66.50% |
| "Detection mAP50" | 93.26% |
| Assembly success | 0.00% (0 of 30 processed frames) |
| Combined score | 79.88% |

These are not performance numbers. The findings below explain why.

### What I found

1. **Every test image is also a training image** (150 of 150).
2. **Assembly success ignores the robot.** The rule is `confidence > 0.5 and deformation < 0.05 and frame_index % 3 != 0`. With perfect perception it tops out at 66.7%, whether the action is normal or absurd.
3. **The example's README reports 83.3% success**, which is above that limit.
4. **The "mAP50" above isn't mAP.** When no training results are available, the metric code uses average detection confidence instead.
5. **Compliant control reverses the motion.** A commanded velocity of `[0.10, 0.05, -0.08]` came out as `[-0.095, -0.052, 0.075]`.
6. **Parts of the proposal aren't implemented.** I found no PyBullet simulation or CNN inspection, force feedback is random numbers, and the manipulation "training" functions are empty TODOs.
7. **Only one component gets scored.** The index files have no label column, so every frame defaults to the RAM class and the other four show 0 frames.

I haven't traced why success comes out as exactly 0% rather than something closer to the 66.7% limit.

### Detector with separate train, validation and test sets

YOLOv8n, up to 30 epochs, image size 640, batch 32, both GPUs.

| Split | Precision | Recall | mAP50 | mAP50-95 |
|---|---|---|---|---|
| Random | 0.992 | 0.987 | 0.999 | 0.956 |
| Time-ordered, with gaps | 0.997 | 1.000 | 1.000 | 0.994 |

These are not comparable with the baseline numbers. They are also less impressive than they look: there is one recording per episode, so test frames look a lot like training frames. This says nothing about new scenes, lighting or camera positions.

### CUDA kernel on two GPUs

For each labelled box, the kernel fits a plane to the depth pixels and returns the RMS distance from it. It ran on 745 depth frames (640×480) and 3,574 boxes.

| Check | Result |
|---|---|
| Largest relative difference from NumPy (50 boxes) | 4.5e-8 |
| Two-GPU output matches one-GPU output | Yes |
| Kernel time, 1 GPU → 2 GPUs | 25.05 ms → 14.64 ms (1.71×) |

These are the numbers from the third run; the second gave 1.79×. The timing covers the kernel only, with data already on the GPUs, not loading or copying.

This is **not** a validated deformation measure. Boxes include background, and the parts aren't flat to begin with.

## Suggested improvements

- Use separate train, validation and test sets, and fail loudly if training fails.
- Compute real mAP, and read real labels for all five components.
- Decide success from what happens after the robot acts, in a physics simulation.
- Fix the sign problem in the compliance controller.
- Correct the results in the example's README.
- Restrict the plane fit to segmentation masks, then test whether it changes when a part really bends.
- Record several episodes per part, so generalisation can be tested.

## Insertion benchmark

A small MuJoCo benchmark in [`insertion/`](insertion/DESIGN.md), where success depends on what the robot does. First result: searching for the slot helps a lot, but using force did no better than searching blindly. It runs on CPU and is separate from the Ianvs example.

## Credits

Benchmark framework: [KubeEdge Ianvs](https://github.com/kubeedge/ianvs). Original example: RONAK-AI647.