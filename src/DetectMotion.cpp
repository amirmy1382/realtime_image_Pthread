#include "pipeline.hpp"
#include "processing.hpp"

void* detectMotion(void* arg) {
    auto* context = static_cast<PipelineContext*>(arg);
    cv::Mat previous;
    Frame frame;
    while (context->motion_input->pop(frame)) {
        ComposeMessage message;
        message.kind = ComposeKind::Motion;
        message.id = frame.id;
        if (!previous.empty())
            message.boxes =
                detectMotion(frame.image, previous, context->motion_workers);
        context->compose_input->push(message);
        previous = frame.image.clone();
    }
    if (context->compose_producers->fetch_sub(1) == 1)
        context->compose_input->shutdown();
    return nullptr;
}
