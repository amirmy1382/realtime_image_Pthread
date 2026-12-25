# Parallelization and Performance Evaluation

The pipeline stages run in separate Pthreads. Filter and motion processing also
support runtime worker counts:

* `--filter-workers N` divides emboss rows across N Pthreads.
* `--motion-workers N` divides frame-difference rows across N Pthreads.

Use the same input and output settings for each run. Suggested measurements:

```bash
/usr/bin/time -p ./build/realtime_image_pthread \
  --input test.mp4 --filter-workers 1 --motion-workers 1
/usr/bin/time -p ./build/realtime_image_pthread \
  --input test.mp4 --filter-workers 4 --motion-workers 4
```

Record frame count, wall time, and output FPS for each run. Speedup is
`baseline wall time / parallel wall time`, or output FPS divided by baseline
FPS. The most likely bottleneck is OpenCV contour/morphology work, queue/display
I/O, or video encoding, so additional filter/motion worker threads may show
limited improvement. Thread-create/join overhead is also significant for short
frames. This project intentionally separates the Pthread pipeline scaling option
from the OpenCV stages so both baseline and scaled modes can be demonstrated.

The repository does not include a fixed test video or hardware-dependent FPS
numbers, so measurements should be added from the presentation machine rather
than fabricated.
