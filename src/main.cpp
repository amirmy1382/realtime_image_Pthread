#include "pipeline.hpp"
#include "stages.hpp"

#include <atomic>
#include <cstring>
#include <iostream>
#include <string>

namespace {

void printUsage(const char* program) {
    std::cout
        << "Usage: " << program
        << " [--input path] [--camera index] [--output path]\n"
        << "       [--filter-workers N] [--motion-workers N]\n";
}

}

int main(int argc, char** argv) {
    std::string input;
    std::string output = "output.mp4";
    int camera = 0;
    int filterWorkers = 1;
    int motionWorkers = 1;

    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--input") && i + 1 < argc) input = argv[++i];
        else if (!std::strcmp(argv[i], "--camera") && i + 1 < argc)
            camera = std::stoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--output") && i + 1 < argc)
            output = argv[++i];
        else if (!std::strcmp(argv[i], "--filter-workers") && i + 1 < argc)
            filterWorkers = std::max(1, std::stoi(argv[++i]));
        else if (!std::strcmp(argv[i], "--motion-workers") && i + 1 < argc)
            motionWorkers = std::max(1, std::stoi(argv[++i]));
        else if (!std::strcmp(argv[i], "--help")) {
            printUsage(argv[0]);
            return 0;
        }
    }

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
    context.input_path = input;
    context.camera_index = camera;
    context.output_path = output;
    context.filter_workers = filterWorkers;
    context.motion_workers = motionWorkers;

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
