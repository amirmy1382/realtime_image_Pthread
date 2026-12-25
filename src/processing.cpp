#include "processing.hpp"

#include <opencv2/imgproc.hpp>

#include <algorithm>

cv::Mat applyEmboss(const cv::Mat& source) {
    cv::Mat output(source.size(), CV_8UC3);
    if (source.empty()) return output;

    cv::Mat gray;
    cv::cvtColor(source, gray, cv::COLOR_BGR2GRAY);
    for (int y = 0; y < gray.rows; ++y) {
        for (int x = 0; x < gray.cols; ++x) {
            int top = std::max(y - 1, 0);
            int bottom = std::min(y + 1, gray.rows - 1);
            int left = std::max(x - 1, 0);
            int right = std::min(x + 1, gray.cols - 1);
            int value = 128 + gray.at<uchar>(bottom, right)
                             - gray.at<uchar>(top, left);
            value = std::clamp(value, 0, 255);
            output.at<cv::Vec3b>(y, x) =
                cv::Vec3b(static_cast<uchar>(value),
                          static_cast<uchar>(value),
                          static_cast<uchar>(value));
        }
    }
    return output;
}

std::vector<cv::Rect> detectMotion(const cv::Mat& current,
                                   const cv::Mat& previous) {
    if (current.empty() || previous.empty() ||
        current.size() != previous.size()) {
        return {};
    }

    cv::Mat currentGray, previousGray, difference(current.size(), CV_8UC1);
    cv::cvtColor(current, currentGray, cv::COLOR_BGR2GRAY);
    cv::cvtColor(previous, previousGray, cv::COLOR_BGR2GRAY);
    for (int y = 0; y < current.rows; ++y) {
        for (int x = 0; x < current.cols; ++x) {
            int value = std::abs(static_cast<int>(currentGray.at<uchar>(y, x)) -
                                 static_cast<int>(previousGray.at<uchar>(y, x)));
            difference.at<uchar>(y, x) = value >= 25 ? 255 : 0;
        }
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
        if (maxX >= minX && maxY >= minY)
            box = cv::Rect(minX, minY, maxX - minX + 1, maxY - minY + 1);
        if (box.area() >= 300) boxes.push_back(box);
    }
    return boxes;
}
