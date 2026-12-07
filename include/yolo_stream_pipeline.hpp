#pragma once

#include <cuda_runtime.h>
#include <opencv2/core.hpp>

#include "trt_engine.hpp"
#include "cuda_stream.cuh"
#include "pinned_vector.cuh"
#include "device_buffer.cuh"
#include "vision_kernels.cuh"
#include "cuda_timer.cuh"
#include "tensor.hpp"

namespace vision
{

class YoloStreamPipeline
{

private:
    int in_width_;
    int in_height_;
    TRTEngine engine_;
    size_t in_size_ = static_cast<size_t>(in_width_ * in_height_ * 3);
    size_t in_bytes_ = in_size_ * sizeof(uint8_t);
    tensor_engine::cuda::CudaStream stream_;
    
    // Query shapes from engine_
    int out_height_{static_cast<int>(engine_.inputDims().d[2])};
    int out_width_{static_cast<int>(engine_.inputDims().d[3])};
    int num_classes_{static_cast<int>(engine_.outputDims().d[1] - 4)};
    int num_boxes_{static_cast<int>(engine_.outputDims().d[2])};

    // Constant
    const size_t max_detections_ = 1024;
    const float conf_threshold_ = 0.5F;
    const float nms_threshold_ = 0.5F;

    // Host pinned
    tensor_engine::cuda::PinnedVector<uint8_t> pinned_in_{in_size_};
    tensor_engine::cuda::PinnedVector<Detection> pinned_dets_{max_detections_};
    tensor_engine::cuda::PinnedVector<int> pinned_det_count_{1};

    // Device VRAM
    tensor_engine::cuda::DeviceBuffer<uint8_t> d_raw_bgr_{in_size_};
    Tensor d_trt_in_{{1, 3, static_cast<size_t>(out_height_), static_cast<size_t>(out_width_)}, Device::CUDA};
    Tensor d_trt_out_{{1, static_cast<size_t>(num_classes_ + 4), static_cast<size_t>(num_boxes_)}, Device::CUDA};
    tensor_engine::cuda::DeviceBuffer<Detection> d_detections_{max_detections_};
    tensor_engine::cuda::DeviceBuffer<int> d_det_count_{1};
    tensor_engine::cuda::DeviceBuffer<Detection> d_final_detections_{max_detections_};
    tensor_engine::cuda::DeviceBuffer<int> d_final_count_{1};

    tensor_engine::cuda::CudaEvent timer_;
    float last_gpu_ms_{0.0F};

public:
    YoloStreamPipeline(int width, int height, const std::string& engine_path);
    ~YoloStreamPipeline() noexcept = default;

    // Delete copy and move assignment
    YoloStreamPipeline(const YoloStreamPipeline& ) noexcept = delete;
    YoloStreamPipeline& operator=(const YoloStreamPipeline& ) noexcept = delete;
    YoloStreamPipeline(YoloStreamPipeline&& ) noexcept = delete;
    YoloStreamPipeline& operator=(YoloStreamPipeline&& ) noexcept = delete; 

    // Non-blocking asynchronous stream
    void submit_async(const cv::Mat& frame);
    std::vector<Detection> sync_and_get_detections();
    float lastGPUTimeMs() const noexcept;
};

} // namespace vision