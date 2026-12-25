#include "pipeline.hpp"

#include <opencv2/imgproc.hpp>

#include <map>
#include <sstream>
#include <vector>

void* composeImage(void* arg) {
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
                for (const cv::Rect& box : motionIt->second)
                    cv::rectangle(output, box, cv::Scalar(0, 255, 255), 2);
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
        if (!popped && context->compose_input->closed()) break;
    }

    for (auto& [id, image] : filtered) {
        if (id >= nextId) context->display_output->push(image.clone());
    }
    context->display_output->shutdown();
    return nullptr;
}
