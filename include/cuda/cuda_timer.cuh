#pragma once

#include <cuda_runtime.h>

namespace tensor_engine::cuda
{

class CudaEvent
{

public:
    CudaEvent();
    ~CudaEvent() noexcept;

    // Delete copy, custom move
    CudaEvent(const CudaEvent&) noexcept = delete;
    CudaEvent& operator=(const CudaEvent&) noexcept = delete;

    CudaEvent(CudaEvent&& other) noexcept;
    CudaEvent& operator=(CudaEvent&& other) noexcept;

    // Methods
    void start(cudaStream_t stream = nullptr);
    void stop(cudaStream_t stream = nullptr);
    float elapsed_ms();

private:
    cudaEvent_t start_;
    cudaEvent_t stop_;
};

} // tensor_engine::cuda