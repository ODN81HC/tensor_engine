#include "yolo_stream_pipeline.hpp"

#include <opencv2/dnn.hpp>

namespace vision
{

YoloStreamPipeline::YoloStreamPipeline(int width, int height, const std::string& engine_path) : in_width_(width), in_height_(height), engine_(engine_path)
{}

void YoloStreamPipeline::submit_async(const cv::Mat& frame)
{
    timer_.start(stream_.get());
    // Copy memory to pinned vector
    std::memcpy(pinned_in_.data(), frame.data, in_bytes_);

    // Copy memory H2D
    cudaMemcpyAsync(d_raw_bgr_.data(), pinned_in_.data(), in_bytes_, cudaMemcpyHostToDevice, stream_.get());
    // Preprocessing kernel launch
    launchYoloPreProcessing(d_raw_bgr_.data(), d_trt_in_.data(), in_width_, in_height_, out_width_, out_height_, stream_.get());
    // Run yolo detection via TRT Engine
    engine_.inferAsync(d_trt_in_.data(), d_trt_out_.data(), stream_.get());
    // Postprocessing kernel launch
    launchYoloPostProcessing(d_trt_out_.data(), d_detections_.data(), d_det_count_.data(), num_boxes_, num_classes_, in_width_, in_height_, out_width_, out_height_, conf_threshold_, static_cast<int>(max_detections_), stream_.get());
    // Copy memory D2H
    cudaMemcpyAsync(pinned_dets_.data(), d_detections_.data(), max_detections_ * sizeof(Detection), cudaMemcpyDeviceToHost, stream_.get());
    cudaMemcpyAsync(pinned_det_count_.data(), d_det_count_.data(), sizeof(int), cudaMemcpyDeviceToHost, stream_.get());
    timer_.stop(stream_.get());
}

std::vector<Detection> YoloStreamPipeline::sync_and_get_detections()
{
    stream_.synchronize();
    last_gpu_ms_ = timer_.elapsed_ms();

    int count = std::min(pinned_det_count_[0], static_cast<int>(max_detections_));
    std::vector<cv::Rect> boxes;
    std::vector<float> scores;
    for (int i = 0; i < count; ++i)
    {
        Detection out_det = pinned_dets_.data()[i];
        boxes.push_back(cv::Rect(static_cast<int>(out_det.x1), static_cast<int>(out_det.y1), static_cast<int>(out_det.x2 - out_det.x1), static_cast<int>(out_det.y2 - out_det.y1)));
        scores.push_back(out_det.score);
    }
    std::vector<int> keep_indices;
    cv::dnn::NMSBoxes(boxes, scores, conf_threshold_, nms_threshold_, keep_indices);

    // Return Detections that is output from keep_indices
    std::vector<Detection> keep_detections;
    for (int indices : keep_indices)
    {
        keep_detections.push_back(pinned_dets_.data()[indices]);
    }
    return keep_detections;
}

float YoloStreamPipeline::lastGPUTimeMs() const noexcept
{
    return last_gpu_ms_;
}

}