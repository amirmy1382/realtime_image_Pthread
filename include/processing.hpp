#pragma once

#include "pipeline.hpp"

#include <opencv2/core.hpp>

cv::Mat applyEmboss(const cv::Mat& source);
std::vector<cv::Rect> detectMotion(const cv::Mat& current,
                                   const cv::Mat& previous);
