#include "pipeline.hpp"
#include "processing.hpp"

void* filterImage(void* arg) {
    auto* context = static_cast<PipelineContext*>(arg);
    Frame frame;
    while (context->filter_input->pop(frame)) {
        cv::Mat filtered = applyEmboss(frame.image, context->filter_workers);
        Frame recordFrame = frame;
        recordFrame.image = filtered.clone();
        context->record_output->push(recordFrame);

        ComposeMessage message;
        message.kind = ComposeKind::Filtered;
        message.id = frame.id;
        message.image = filtered.clone();
        context->compose_input->push(message);
    }
    context->record_output->shutdown();
    if (context->compose_producers->fetch_sub(1) == 1)
        context->compose_input->shutdown();
    return nullptr;
}
