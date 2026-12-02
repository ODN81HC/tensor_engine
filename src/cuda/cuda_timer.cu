#include "cuda_timer.cuh"

namespace tensor_engine::cuda
{

CudaEvent::CudaEvent()
{
    cudaEventCreate(&start_);
    cudaEventCreate(&stop_);
}

CudaEvent::~CudaEvent() noexcept
{
    cudaEventDestroy(start_);
    cudaEventDestroy(stop_);
}

CudaEvent::CudaEvent(CudaEvent&& other) noexcept : start_(other.start_), stop_(other.stop_)
{
    other.start_ = nullptr;
    other.stop_ = nullptr;
}

CudaEvent& CudaEvent::operator=(CudaEvent&& other) noexcept
{
    if (this != &other)
    {
        if (start_ != nullptr && stop_ != nullptr)
        {
            // Destroy this start_ and stop_
            cudaEventDestroy(start_);
            cudaEventDestroy(stop_);
        }
        // Steal other ptrs
        start_ = other.start_;
        stop_ = other.stop_;
        // Make other's ptrs nullptr
        other.start_ = nullptr;
        other.stop_ = nullptr;
    }
    return *this;
}

void CudaEvent::start(cudaStream_t stream)
{
    cudaEventRecord(start_, stream);
}

void CudaEvent::stop(cudaStream_t stream)
{
    cudaEventRecord(stop_, stream);
}

float CudaEvent::elapsed_ms()
{
    float ms = 0.0F;
    cudaEventElapsedTime(&ms, start_, stop_);
    return ms;
}

}