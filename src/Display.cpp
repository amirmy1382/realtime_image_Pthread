#include "pipeline.hpp"

#include <opencv2/highgui.hpp>

#include <iostream>

void runDisplay(PipelineContext* context) {
    cv::namedWindow("Realtime Pipeline", cv::WINDOW_AUTOSIZE);
    for (;;) {
        cv::Mat frame;
        cv::Mat newest;
        while (context->display_output->tryPop(frame)) newest = frame;
        if (!newest.empty()) cv::imshow("Realtime Pipeline", newest);
        if (context->display_output->closed() && newest.empty()) break;

        int key = cv::waitKey(30);
        if (key == 'm' || key == 'M') {
            bool enabled = !context->internal_parallel->load(std::memory_order_relaxed);
            context->internal_parallel->store(enabled, std::memory_order_relaxed);
            std::cout << "Internal processing Pthreads: "
                      << (enabled ? "ON" : "OFF") << "\n";
        } else if (key == 'p' || key == 'P') {
            pthread_mutex_lock(context->control_mutex);
            *context->paused = true;
            pthread_mutex_unlock(context->control_mutex);
        } else if (key == 'r' || key == 'R') {
            pthread_mutex_lock(context->control_mutex);
            *context->paused = false;
            pthread_cond_signal(context->control_condition);
            pthread_mutex_unlock(context->control_mutex);
        } else if (key == 'q' || key == 'Q' || key == 27) {
            pthread_mutex_lock(context->control_mutex);
            *context->quit = true;
            pthread_cond_broadcast(context->control_condition);
            pthread_mutex_unlock(context->control_mutex);
            break;
        }
    }
    cv::destroyAllWindows();
}
