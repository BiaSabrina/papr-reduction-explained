[Home](README.md) · [Neural networks](neural-networks.md) · [Reinforcement learning](reinforcement-learning.md) · **Projections**

# Projections

**A projection takes you to the closest point of a set.** If you stand outside a park and walk to the nearest point of its border, you made a projection. No training is needed, only geometry.

<p><img src="assets/projections.svg" width="100%" alt="Two sets: signals with low peaks and signals that carry the original data. A path starts on the right and bounces between them until it reaches the place where they meet."></p>

## Two wishes, two sets

We want a signal that satisfies two wishes at the same time:

1. **Low peaks.** No point of the signal goes above a limit.
2. **Original data.** The data subcarriers did not change.

Each wish is a set of signals. A signal that belongs to both sets is a solution.

## How it works

1. **Cut the peaks.** Every point above the limit goes down to the limit. This is the projection onto the first set, and it damages the data a little.
2. **Put the data back.** The data subcarriers return to their original values, and only the reserved tones keep the change. This is the projection onto the second set, and some peaks come back, but lower.
3. **Repeat.** The signal moves back and forth, and each round leaves it closer to both sets.

This works because both sets are **convex**. In a convex set, the straight line between two points of the set never leaves the set. When convex sets have a point in common, these alternating projections move toward one. The method is known as **projections onto convex sets**, or POCS.

## Try it

[`projections.py`](code/projections.py) applies the method to 500 random symbols with 64 subcarriers, 10 of them reserved, and a limit of 6 dB.

<p><img src="assets/result-projections.svg" width="100%" alt="The average PAPR goes from 7.4 dB to 6.0 dB in 200 rounds of projection. It falls fast at the beginning and slowly at the end."></p>

The PAPR falls fast in the first rounds and slowly in the last ones. The data is exactly the same at the end, and the code checks it.

## Be careful

If the limit is too low, the two sets have no point in common. Then the method stops at a compromise, with the original data and with peaks above the limit.

## Read more

- [On Projection Algorithms for Solving Convex Feasibility Problems](https://doi.org/10.1137/S0036144593251710), by Bauschke and Borwein, SIAM Review, 1996
- [A Survey of PAPR Techniques Based on Machine Learning](https://doi.org/10.3390/s24061918), Sensors, 2024, for the PAPR problem and other solutions

**Back to:** [all lessons](README.md)
