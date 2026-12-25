#pragma once

#include "pipeline.hpp"

void* captureVideo(void* arg);
void* filterImage(void* arg);
void* detectMotion(void* arg);
void* recordVideo(void* arg);
void* composeImage(void* arg);

// Display runs on the main thread so all OpenCV window calls stay together.
void runDisplay(PipelineContext* context);
