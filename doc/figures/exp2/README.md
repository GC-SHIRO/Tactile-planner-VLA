# Experiment 2: touch vs no-touch on the robot (2026-12-22)

Protocol: [exp2_success_rate.md](../../exp2_success_rate.md). Each figure is stored as PNG (300 dpi) and PDF.

**Fig. 1** (`fig1_outcome`). Lid-tightening performance with and without touch (n = 20 trials per model). (a) Success rate; error bars are 95% Wilson intervals. (b) Final lid rotation; the dashed line marks the tight position (450°). Inset: enlarged view of the with-touch group. (c) Rotation per grasp, shown as the median of each trial. Boxes show the median and interquartile range; whiskers extend to the furthest points within 1.5 times that range. \*\*\* p < 0.001; Fisher's exact test in (a), two-sided Mann–Whitney U test in (b, c).

**Fig. 2** (`fig2_time_course`). Time course of the trials. (a) Cumulative joint 6 rotation while the gripper is closed, mean ± SD; after a trial ends, its last value is held. Joint 6 rotation can exceed 450° because the gripper may slip on the lid once it is tight. (b) Share of trials in which the stop head had triggered with the lid tight. All trials without touch reached the 71.4 s limit.

Notes on the data:

- 18/20 in Fig. 1(a): `touch_01` and `touch_13` crashed on non-finite tactile values before the stop head triggered, so they do not count as an autonomous stop. `touch_07` crashed the same way after the trigger, while the gripper was opening, and does count.
- Final lid rotation is 450° minus the residual angle read by hand.
