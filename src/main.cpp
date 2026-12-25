#include "pipeline.hpp"
#include "stages.hpp"
#include "app.hpp"

#include <atomic>
#include <algorithm>
#include <iostream>
#include <thread>

int main(int argc, char** argv) {
    AppConfig config;
    if (!parseArguments(argc, argv, config)) return 0;

    ThreadQueue<Frame> filterInput(32);
    ThreadQueue<Frame> motionInput(32);
    ThreadQueue<Frame> recordOutput(64);
    ThreadQueue<ComposeMessage> composeInput(64);
    ThreadQueue<cv::Mat> displayOutput(16);
    std::atomic<int> composeProducers(2);

    pthread_mutex_t controlMutex;
    pthread_cond_t controlCondition;
    pthread_mutex_init(&controlMutex, nullptr);
    pthread_cond_init(&controlCondition, nullptr);
    bool paused = false;
    bool quit = false;
    std::atomic<bool> internalParallel(false);

    PipelineContext context;
    context.filter_input = &filterInput;
    context.motion_input = &motionInput;
    context.record_output = &recordOutput;
    context.compose_input = &composeInput;
    context.display_output = &displayOutput;
    context.compose_producers = &composeProducers;
    context.control_mutex = &controlMutex;
    context.control_condition = &controlCondition;
    context.paused = &paused;
    context.quit = &quit;
    context.internal_parallel = &internalParallel;
    context.processing_workers =
        static_cast<int>(std::min(4u,
                                  std::max(1u,
                                           std::thread::hardware_concurrency())));
    context.input_path = config.input_path;
    context.camera_index = config.camera_index;
    context.output_path = config.output_path;

    pthread_t workers[5];
    void* (*functions[5])(void*) = {
        captureVideo, filterImage, detectMotion, composeImage, recordVideo
    };

    int created = 0;
    for (void* (*function)(void*) : functions) {
        if (pthread_create(&workers[created], nullptr, function, &context) != 0) {
            pthread_mutex_lock(&controlMutex);
            quit = true;
            pthread_cond_broadcast(&controlCondition);
            pthread_mutex_unlock(&controlMutex);
            filterInput.shutdown();
            motionInput.shutdown();
            recordOutput.shutdown();
            composeInput.shutdown();
            displayOutput.shutdown();
            for (int i = 0; i < created; ++i) pthread_join(workers[i], nullptr);
            pthread_cond_destroy(&controlCondition);
            pthread_mutex_destroy(&controlMutex);
            std::cerr << "Failed to create a worker thread.\n";
            return 1;
        }
        ++created;
    }

    runDisplay(&context);

    pthread_mutex_lock(&controlMutex);
    quit = true;
    pthread_cond_broadcast(&controlCondition);
    pthread_mutex_unlock(&controlMutex);

    for (pthread_t& worker : workers) pthread_join(worker, nullptr);
    pthread_cond_destroy(&controlCondition);
    pthread_mutex_destroy(&controlMutex);
    return 0;
}
