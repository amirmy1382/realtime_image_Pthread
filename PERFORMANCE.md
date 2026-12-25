# Parallelization and Performance Evaluation

The current implementation parallelizes the six pipeline roles; Capture,
Filter, Motion, Compose, Record, and Display (Display is the main thread).
Processing algorithms inside those stage threads are serial and will remain so
until the separate scaling phase.

Use the same input and output settings for baseline and scaled runs in the later
scaling implementation. Speedup is baseline wall time divided by parallel wall
time, or output FPS divided by baseline FPS.

Likely bottlenecks include OpenCV contour/morphology work, queue/display I/O,
and video encoding. The repository does not include a fixed test video or
hardware-dependent FPS numbers, so measurements should come from the presentation
machine rather than fabricated values.
