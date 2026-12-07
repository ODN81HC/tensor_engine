#pragma once

#include <sstream>
#include <memory>
#include <vector>
#include <unordered_map>

#include <cuda_runtime.h>
#include <NvInfer.h>

namespace vision
{

struct TensorInfo {
    std::string name;
    nvinfer1::Dims dims;
};

class TRTLogger : public nvinfer1::ILogger
{

public:
    TRTLogger() {}
    static TRTLogger& instance()
    {
        static TRTLogger logger;
        return logger;
    }

private:
    void log(Severity severity, const char* msg) noexcept override;
};

class TRTEngine
{

public:
    explicit TRTEngine(const std::string& engine_path);
    ~TRTEngine() = default;

    // Delete copy and move
    TRTEngine(const TRTEngine&) noexcept = delete;
    TRTEngine& operator=(const TRTEngine&) noexcept = delete;
    TRTEngine(TRTEngine&&) noexcept = delete;
    TRTEngine& operator=(TRTEngine &&) noexcept = delete;

    void inferAsync(const void* d_input, void* d_output, cudaStream_t stream);
    void inferAsync(const std::vector<const void*>& d_input, const std::vector<void*>& d_output, cudaStream_t stream);
    // Getters
    const std::string& inputName() const;
    const std::string& outputName() const;
    const nvinfer1::Dims& inputDims() const;
    const nvinfer1::Dims& outputDims() const;
    std::vector<TensorInfo> inputs();
    std::vector<TensorInfo> outputs();

private:
    std::unique_ptr<nvinfer1::IRuntime> runtime_;
    std::unique_ptr<nvinfer1::ICudaEngine> engine_;
    std::unique_ptr<nvinfer1::IExecutionContext> context_;

    std::vector<TensorInfo> inputs_;
    std::vector<TensorInfo> outputs_;
};

} // namespace vision
