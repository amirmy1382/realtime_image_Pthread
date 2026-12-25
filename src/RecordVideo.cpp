#include "pipeline.hpp"

#include <opencv2/videoio.hpp>

#include <iostream>

void* recordVideo(void* arg) {
    auto* context = static_cast<PipelineContext*>(arg);
    cv::VideoWriter writer;
    Frame frame;
    bool opened = false;
    while (context->record_output->pop(frame)) {
        if (!opened) {
            writer.open(context->output_path,
                        cv::VideoWriter::fourcc('m', 'p', '4', 'v'),
                        30.0, frame.image.size(), true);
            if (!writer.isOpened())
                std::cerr << "Could not open output video: "
                          << context->output_path << "\n";
            opened = true;
        }
        if (writer.isOpened()) writer.write(frame.image);
    }
    if (writer.isOpened()) writer.release();
    return nullptr;
}
