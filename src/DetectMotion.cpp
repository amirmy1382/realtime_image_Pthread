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
        if (!previous.empty()) {
            int workers = context->internal_parallel->load(std::memory_order_relaxed)
                              ? context->processing_workers : 1;
            message.boxes = detectMotion(frame.image, previous, workers);
        }
        context->compose_input->push(message);
        previous = frame.image.clone();
    }
    if (context->compose_producers->fetch_sub(1) == 1)
        context->compose_input->shutdown();
    return nullptr;
}
