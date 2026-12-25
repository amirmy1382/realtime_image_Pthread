#include "pipeline.hpp"
#include "processing.hpp"

#include <opencv2/highgui.hpp>
#include <opencv2/videoio.hpp>

#include <atomic>
#include <chrono>
#include <cstring>
#include <ctime>
#include <iomanip>
#include <iostream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

namespace {

void* captureThread(void* arg) {
    auto* context = static_cast<PipelineContext*>(arg);
    cv::VideoCapture capture;
    bool synthetic = false;
    if (!context->input_path.empty()) {
        capture.open(context->input_path);
    } else {
        capture.open(context->camera_index);
    }
    if (!capture.isOpened()) {
        synthetic = true;
        std::cerr << "Capture source unavailable; using synthetic frames.\n";
    }

    cv::Size size(640, 480);
    cv::Mat syntheticFrame(size, CV_8UC3);
    std::uint64_t id = 1;
    int syntheticIndex = 0;
    for (;;) {
        pthread_mutex_lock(context->control_mutex);
        while (*context->paused && !*context->quit) {
            pthread_cond_wait(context->control_condition, context->control_mutex);
        }
        bool shouldQuit = *context->quit;
        pthread_mutex_unlock(context->control_mutex);
        if (shouldQuit) break;

        cv::Mat image;
        if (synthetic) {
            syntheticFrame.setTo(cv::Scalar(35, 45, 55));
            cv::rectangle(syntheticFrame,
                          cv::Rect(150 + (syntheticIndex * 3) % 250, 150, 90, 70),
                          cv::Scalar(220, 180, 60), cv::FILLED);
            cv::circle(syntheticFrame, cv::Point(320, 240), 45,
                       cv::Scalar(70, 190, 230), 4);
            image = syntheticFrame.clone();
            if (++syntheticIndex > 900) break;
            struct timespec delay {0, 33 * 1000000L};
            nanosleep(&delay, nullptr);
        } else if (!capture.read(image) || image.empty()) {
            break;
        }

        if (image.rows != size.height || image.cols != size.width) {
            cv::resize(image, image, size);
        }
        Frame frame;
        frame.id = id++;
        frame.timestamp = std::chrono::steady_clock::now();
        frame.image = image.clone();
        context->filter_input->push(frame);

        Frame motionFrame = frame;
        motionFrame.image = frame.image.clone();
        context->motion_input->push(motionFrame);
    }
    context->filter_input->shutdown();
    context->motion_input->shutdown();
    return nullptr;
}

void* filterThread(void* arg) {
    auto* context = static_cast<PipelineContext*>(arg);
    Frame frame;
    while (context->filter_input->pop(frame)) {
        cv::Mat filtered = applyEmboss(frame.image, context->filter_workers);
        Frame recordFrame = frame;
        recordFrame.image = filtered.clone();
        context->record_output->push(recordFrame);

        ComposeMessage message;
        message.kind = ComposeKind::Filtered;
        message.id = frame.id;
        message.image = filtered.clone();
        context->compose_input->push(message);
    }
    context->record_output->shutdown();
    if (context->compose_producers->fetch_sub(1) == 1) {
        context->compose_input->shutdown();
    }
    return nullptr;
}

void* motionThread(void* arg) {
    auto* context = static_cast<PipelineContext*>(arg);
    cv::Mat previous;
    Frame frame;
    while (context->motion_input->pop(frame)) {
        ComposeMessage message;
        message.kind = ComposeKind::Motion;
        message.id = frame.id;
        if (!previous.empty()) {
            message.boxes =
                detectMotion(frame.image, previous, context->motion_workers);
        }
        context->compose_input->push(message);
        previous = frame.image.clone();
    }
    if (context->compose_producers->fetch_sub(1) == 1) {
        context->compose_input->shutdown();
    }
    return nullptr;
}

void* composeThread(void* arg) {
    auto* context = static_cast<PipelineContext*>(arg);
    std::map<std::uint64_t, cv::Mat> filtered;
    std::map<std::uint64_t, std::vector<cv::Rect>> motion;
    std::map<std::uint64_t, std::chrono::steady_clock::time_point> received;
    std::uint64_t nextId = 1;
    const auto motionDeadline = std::chrono::milliseconds(250);

    for (;;) {
        ComposeMessage message;
        bool popped = context->compose_input->timedPop(message, 50);
        if (popped) {
            if (message.kind == ComposeKind::Filtered) {
                filtered[message.id] = message.image.clone();
                received[message.id] = std::chrono::steady_clock::now();
            } else {
                motion[message.id] = message.boxes;
            }
        }

        for (;;) {
            auto filteredIt = filtered.find(nextId);
            if (filteredIt == filtered.end()) break;
            auto receivedIt = received.find(nextId);
            auto motionIt = motion.find(nextId);
            bool motionReady = motionIt != motion.end();
            bool deadlinePassed = receivedIt != received.end() &&
                                  std::chrono::steady_clock::now() - receivedIt->second
                                      >= motionDeadline;
            if (!motionReady && !deadlinePassed) break;

            cv::Mat output = filteredIt->second.clone();
            if (motionReady) {
                for (const cv::Rect& box : motionIt->second) {
                    cv::rectangle(output, box, cv::Scalar(0, 255, 255), 2);
                }
            }
            std::ostringstream label;
            label << "Frame " << nextId;
            cv::putText(output, label.str(), cv::Point(15, 30),
                        cv::FONT_HERSHEY_SIMPLEX, 0.8,
                        cv::Scalar(0, 255, 255), 2);
            context->display_output->push(output);
            filtered.erase(filteredIt);
            motion.erase(nextId);
            received.erase(nextId);
            ++nextId;
        }

        if (!popped && context->compose_input->closed()) {
            break;
        }
    }

    for (auto& [id, image] : filtered) {
        if (id >= nextId) {
            context->display_output->push(image.clone());
        }
    }
    context->display_output->shutdown();
    return nullptr;
}

void* recordThread(void* arg) {
    auto* context = static_cast<PipelineContext*>(arg);
    cv::VideoWriter writer;
    Frame frame;
    bool opened = false;
    while (context->record_output->pop(frame)) {
        if (!opened) {
            writer.open(context->output_path,
                        cv::VideoWriter::fourcc('m', 'p', '4', 'v'),
                        30.0, frame.image.size(), true);
            if (!writer.isOpened()) {
                std::cerr << "Could not open output video: "
                          << context->output_path << "\n";
            }
            opened = true;
        }
        if (writer.isOpened()) writer.write(frame.image);
    }
    if (writer.isOpened()) writer.release();
    return nullptr;
}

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

    pthread_t threads[5];
    void* (*functions[5])(void*) = {
        composeThread, motionThread, filterThread, recordThread, captureThread
    };
    const char* names[5] = {"compose", "motion", "filter", "record", "capture"};

    int created = 0;
    for (int i = 0; i < 5; ++i) {
        if (pthread_create(&threads[i], nullptr, functions[i], &context) != 0) {
            std::cerr << "Failed to create " << names[i] << " thread.\n";
            pthread_mutex_lock(&controlMutex);
            quit = true;
            pthread_cond_broadcast(&controlCondition);
            pthread_mutex_unlock(&controlMutex);
            filterInput.shutdown();
            motionInput.shutdown();
            recordOutput.shutdown();
            composeInput.shutdown();
            displayOutput.shutdown();
            for (int j = 0; j < created; ++j) pthread_join(threads[j], nullptr);
            pthread_cond_destroy(&controlCondition);
            pthread_mutex_destroy(&controlMutex);
            return 1;
        }
        ++created;
    }

    cv::namedWindow("Realtime Pipeline", cv::WINDOW_AUTOSIZE);
    for (;;) {
        cv::Mat frame;
        cv::Mat newest;
        while (displayOutput.tryPop(frame)) newest = frame;
        if (!newest.empty()) cv::imshow("Realtime Pipeline", newest);
        if (displayOutput.closed() && newest.empty()) break;

        int key = cv::waitKey(30);
        if (key == 'p' || key == 'P') {
            pthread_mutex_lock(&controlMutex);
            paused = true;
            pthread_mutex_unlock(&controlMutex);
        } else if (key == 'r' || key == 'R') {
            pthread_mutex_lock(&controlMutex);
            paused = false;
            pthread_cond_signal(&controlCondition);
            pthread_mutex_unlock(&controlMutex);
        } else if (key == 'q' || key == 'Q' || key == 27) {
            pthread_mutex_lock(&controlMutex);
            quit = true;
            pthread_cond_broadcast(&controlCondition);
            pthread_mutex_unlock(&controlMutex);
            break;
        }
    }

    if (!quit) {
        pthread_mutex_lock(&controlMutex);
        quit = true;
        pthread_cond_broadcast(&controlCondition);
        pthread_mutex_unlock(&controlMutex);
    }
    for (int i = 0; i < created; ++i) pthread_join(threads[i], nullptr);
    cv::destroyAllWindows();
    pthread_cond_destroy(&controlCondition);
    pthread_mutex_destroy(&controlMutex);
    return 0;
}
