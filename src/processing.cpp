#include "processing.hpp"

#include <opencv2/imgproc.hpp>

#include <pthread.h>

#include <algorithm>

namespace {
struct EmbossBlock {
    const cv::Mat* gray;
    cv::Mat* output;
    int y0;
    int y1;
};

void* embossBlock(void* data) {
    auto* block = static_cast<EmbossBlock*>(data);
    for (int y = block->y0; y < block->y1; ++y) {
        for (int x = 0; x < block->gray->cols; ++x) {
            int top = std::max(y - 1, 0);
            int bottom = std::min(y + 1, block->gray->rows - 1);
            int left = std::max(x - 1, 0);
            int right = std::min(x + 1, block->gray->cols - 1);
            int value = 128 + block->gray->at<uchar>(bottom, right)
                             - block->gray->at<uchar>(top, left);
            value = std::clamp(value, 0, 255);
            block->output->at<cv::Vec3b>(y, x) =
                cv::Vec3b(static_cast<uchar>(value),
                          static_cast<uchar>(value),
                          static_cast<uchar>(value));
        }
    }
    return nullptr;
}

struct MotionBlock {
    const cv::Mat* currentGray;
    const cv::Mat* previousGray;
    cv::Mat* difference;
    int y0;
    int y1;
};

void* motionBlock(void* data) {
    auto* block = static_cast<MotionBlock*>(data);
    for (int y = block->y0; y < block->y1; ++y) {
        for (int x = 0; x < block->currentGray->cols; ++x) {
            int value = std::abs(static_cast<int>(block->currentGray->at<uchar>(y, x)) -
                                 static_cast<int>(block->previousGray->at<uchar>(y, x)));
            block->difference->at<uchar>(y, x) =
                value >= 25 ? 255 : 0;
        }
    }
    return nullptr;
}
}

cv::Mat applyEmboss(const cv::Mat& source, int workers) {
    cv::Mat output(source.size(), CV_8UC3);
    if (source.empty()) return output;
    cv::Mat gray;
    cv::cvtColor(source, gray, cv::COLOR_BGR2GRAY);

    workers = std::max(1, std::min(workers, source.rows));
    std::vector<EmbossBlock> blocks(workers);
    std::vector<pthread_t> threads(workers);
    int stride = (source.rows + workers - 1) / workers;
    for (int i = 0; i < workers; ++i) {
        blocks[i] = {&gray, &output, i * stride,
                     std::min((i + 1) * stride, source.rows)};
        if (blocks[i].y0 >= blocks[i].y1) continue;
        if (i == 0) continue;
        pthread_create(&threads[i], nullptr, embossBlock, &blocks[i]);
    }
    embossBlock(&blocks[0]);
    for (int i = 1; i < workers; ++i) {
        if (blocks[i].y0 < blocks[i].y1) pthread_join(threads[i], nullptr);
    }
    return output;
}

std::vector<cv::Rect> detectMotion(const cv::Mat& current,
                                   const cv::Mat& previous,
                                   int workers) {
    if (current.empty() || previous.empty() ||
        current.size() != previous.size()) {
        return {};
    }

    cv::Mat difference(current.size(), CV_8UC1);
    cv::Mat currentGray, previousGray;
    cv::cvtColor(current, currentGray, cv::COLOR_BGR2GRAY);
    cv::cvtColor(previous, previousGray, cv::COLOR_BGR2GRAY);
    workers = std::max(1, std::min(workers, current.rows));
    std::vector<MotionBlock> blocks(workers);
    std::vector<pthread_t> threads(workers);
    int stride = (current.rows + workers - 1) / workers;
    for (int i = 0; i < workers; ++i) {
        blocks[i] = {&currentGray, &previousGray, &difference, i * stride,
                     std::min((i + 1) * stride, current.rows)};
        if (blocks[i].y0 >= blocks[i].y1) continue;
        if (i == 0) continue;
        pthread_create(&threads[i], nullptr, motionBlock, &blocks[i]);
    }
    motionBlock(&blocks[0]);
    for (int i = 1; i < workers; ++i) {
        if (blocks[i].y0 < blocks[i].y1) pthread_join(threads[i], nullptr);
    }

    cv::morphologyEx(difference, difference, cv::MORPH_OPEN,
                     cv::getStructuringElement(cv::MORPH_RECT, cv::Size(5, 5)));
    cv::morphologyEx(difference, difference, cv::MORPH_CLOSE,
                     cv::getStructuringElement(cv::MORPH_RECT, cv::Size(11, 11)));
    std::vector<std::vector<cv::Point>> contours;
    cv::findContours(difference, contours, cv::RETR_EXTERNAL,
                     cv::CHAIN_APPROX_SIMPLE);
    std::vector<cv::Rect> boxes;
    for (const auto& contour : contours) {
        cv::Rect box;
        int minX = current.cols, minY = current.rows;
        int maxX = -1, maxY = -1;
        for (const cv::Point& point : contour) {
            minX = std::min(minX, point.x);
            minY = std::min(minY, point.y);
            maxX = std::max(maxX, point.x);
            maxY = std::max(maxY, point.y);
        }
        if (maxX >= minX && maxY >= minY) {
            box = cv::Rect(minX, minY, maxX - minX + 1, maxY - minY + 1);
        }
        if (box.area() >= 300) boxes.push_back(box);
    }
    return boxes;
}
