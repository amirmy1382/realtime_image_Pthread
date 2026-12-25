# Real-time Pthreads Image Pipeline

This project implements a bounded-queue Pthreads pipeline with Capture, Filter,
Motion Detection, Compose, Record, and main-thread Display stages.

The worker entry points are kept in separate stage files:
`CaptureVideo.cpp`, `FilterImage.cpp`, `DetectMotion.cpp`, `ComposeImage.cpp`,
`RecordVideo.cpp`, and `Display.cpp`. `main.cpp` only parses configuration,
creates queues/context/threads, runs Display, and joins/shutdowns workers.
Shared image algorithms remain serial in `processing.cpp`; stage-level scaling
is intentionally not implemented inside these stage threads.

```bash
cmake -S . -B build
cmake --build build
./build/realtime_image_pthread --camera 0 --output output.mp4
```

Use `--input <video>` to read a file. Processing scaling can be selected at
runtime:

```bash
./build/realtime_image_pthread --filter-workers 4 --motion-workers 4
```

Window controls: `p` pauses capture, `r` resumes capture, and `q` or Escape
quits. If no capture source is available, the program uses synthetic frames.
Press `m` to toggle internal processing Pthreads on/off. The six-stage Pthread
pipeline remains active in both modes.
