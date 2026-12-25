# Serial Real-Time Image Pipeline

This is the serial (non-Pthreads) OpenCV baseline for the parallel programming assignment.

## Requirements

- C++11 compiler
- CMake 3.16 or newer
- OpenCV 4

### macOS package installation

Using MacPorts:

```sh
sudo port install cmake opencv4
```

### Ubuntu/Debian package installation

```sh
sudo apt update
sudo apt install build-essential cmake libopencv-dev
```

## Build

```sh
cmake -S . -B build
cmake --build build -j
```

MacPorts OpenCV is configured automatically by [CMakeLists.txt](CMakeLists.txt).

## Run

Use a camera:

```sh
./build/realtime_image 0 filtered_output.mp4 30
```

Use a video file:

```sh
./build/realtime_image input.mp4 filtered_output.mp4 30
```

Arguments:

1. Camera index or input video path (default: `0`)
2. Filtered output video path (default: `filtered_output.mp4`)
3. Output FPS (default: `30`; a video file uses its source FPS)

## Controls

- `p`: pause/resume frame capture
- `q` or `Esc`: close the application

The serialized pipeline stages are:

1. Capture
2. Emboss filtering
3. Pixel-difference motion detection
4. Composition
5. Recording
6. Display

The final window contains motion rectangles on the embossed image. The output video contains the embossed frames without motion rectangles.
