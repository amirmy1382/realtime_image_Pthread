#include "pipeline.hpp"

#include <opencv2/imgproc.hpp>
#include <opencv2/videoio.hpp>

#include <ctime>
#include <iostream>

void* captureVideo(void* arg) {
    auto* context = static_cast<PipelineContext*>(arg);
    cv::VideoCapture capture;
    if (!context->input_path.empty()) capture.open(context->input_path);
    else capture.open(context->camera_index);
    bool synthetic = !capture.isOpened();
    if (synthetic)
        std::cerr << "Capture source unavailable; using synthetic frames.\n";

    cv::Size size(640, 480);
    cv::Mat syntheticFrame(size, CV_8UC3);
    std::uint64_t id = 1;
    int syntheticIndex = 0;
    for (;;) {
        pthread_mutex_lock(context->control_mutex);
        while (*context->paused && !*context->quit)
            pthread_cond_wait(context->control_condition, context->control_mutex);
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

        if (image.rows != size.height || image.cols != size.width)
            cv::resize(image, image, size);
        Frame frame;
        frame.id = id++;
        frame.timestamp = std::chrono::steady_clock::now();
        frame.image = image.clone();
        context->filter_input->push(frame);
        context->motion_input->push(frame);
    }
    context->filter_input->shutdown();
    context->motion_input->shutdown();
    return nullptr;
}
