#pragma once

#include "queue.hpp"

#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <vector>

struct Frame {
    std::uint64_t id = 0;
    std::chrono::steady_clock::time_point timestamp;
    cv::Mat image;
};

enum class ComposeKind { Filtered, Motion };

struct ComposeMessage {
    ComposeKind kind;
    std::uint64_t id = 0;
    cv::Mat image;
    std::vector<cv::Rect> boxes;
};

struct PipelineContext {
    ThreadQueue<Frame>* filter_input;
    ThreadQueue<Frame>* motion_input;
    ThreadQueue<Frame>* record_output;
    ThreadQueue<ComposeMessage>* compose_input;
    ThreadQueue<cv::Mat>* display_output;
    std::atomic<int>* compose_producers;

    pthread_mutex_t* control_mutex;
    pthread_cond_t* control_condition;
    bool* paused;
    bool* quit;
    std::atomic<bool>* internal_parallel;
    int processing_workers = 1;

    std::string input_path;
    int camera_index = 0;
    std::string output_path;
};
