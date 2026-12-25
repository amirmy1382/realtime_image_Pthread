#include "pipeline.hpp"
#include "processing.hpp"

void* filterImage(void* arg) {
    auto* context = static_cast<PipelineContext*>(arg);
    Frame frame;
    while (context->filter_input->pop(frame)) {
        int workers = context->internal_parallel->load(std::memory_order_relaxed)
                          ? context->processing_workers : 1;
        cv::Mat filtered = applyEmboss(frame.image, workers);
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
