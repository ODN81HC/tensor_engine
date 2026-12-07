#include "trt_engine.hpp"

#include <fstream>
#include <iostream>
#include <stdexcept>

namespace vision
{
TRTEngine::TRTEngine(const std::string& engine_path)
{
    // Read .engine file into std::vector<char>
    std::ifstream engine_file(engine_path, std::ios::binary | std::ios::ate);
    if (!engine_file.is_open())
    {
        throw std::invalid_argument{"Cannot open the engine file. Please check if the directory is available for the .engine file is valid."};
    }
    auto fsize = engine_file.tellg();
    if (fsize <= 0)
    {
        throw std::runtime_error{"Engine file is empty of unreachable."};
    }
    std::vector<char> buffer(static_cast<size_t>(fsize)); // This is temp CPU RAM
    engine_file.seekg(0, std::ios::beg);
    engine_file.read(buffer.data(), fsize);

    // Create runtime
    runtime_.reset(nvinfer1::createInferRuntime(TRTLogger::instance()));
    if (!runtime_)
    {
        throw std::runtime_error{"Cannot reset runtime."};
    }
    // Deserialize engine: Call this to cudaMalloc() + cudaMemcpy(H2D) to engine_ in VRAM
    engine_.reset(runtime_->deserializeCudaEngine(buffer.data(), buffer.size()));
    if (!engine_)
    {
        throw std::runtime_error{"Cannot reset engine."};
    }
    // Create execution context: Create model graph (just like in PyTorch)
    context_.reset(engine_->createExecutionContext());
    if (!context_)
    {
        throw std::runtime_error{"Cannot reset context."};
    }
    
    // Inspect I/O tensor
    for (int32_t i = 0; i < engine_->getNbIOTensors(); ++i)
    {
        const char* name = engine_->getIOTensorName(i);
        if (engine_->getTensorIOMode(name) == nvinfer1::TensorIOMode::kINPUT)
        {
            inputs_.push_back({name, engine_->getTensorShape(name)});
        }
        else if (engine_->getTensorIOMode(name) == nvinfer1::TensorIOMode::kOUTPUT)
        {
            outputs_.push_back({name, engine_->getTensorShape(name)});
        }
    }
}

// Act like a launcher, but for NN
void TRTEngine::inferAsync(const void* d_input, void* d_output, cudaStream_t stream)
{
    inferAsync(std::vector<const void*>{d_input}, std::vector<void*>{d_output}, stream);
}

void TRTEngine::inferAsync(const std::vector<const void*>& d_input, const std::vector<void*>& d_output, cudaStream_t stream)
{
    // Validate sizes match
    if (d_input.size() == inputs_.size() && d_output.size() == outputs_.size())
    {
        // Loop over inputs outputs, bind device buffers to tensor names
        for (size_t i = 0; i < inputs_.size(); ++i)
        {
            context_->setTensorAddress(inputs_.at(i).name.c_str(), const_cast<void*>(d_input.at(i)));
        }
        for (size_t j = 0; j < outputs_.size(); ++j)
        {
            context_->setTensorAddress(outputs_.at(j).name.c_str(), const_cast<void*>(d_output.at(j)));
        }
    }
    else
    {
        throw std::invalid_argument{"Input/Ouput vector size doesn't match the required TRTEngine."};
    }
    // Launch asynchronous inference
    if (!context_->enqueueV3(stream))
    {
        throw std::runtime_error("TensorRT enqueueV3 failed");
    }
}

// Getters
const std::string& TRTEngine::inputName() const
{
    return inputs_.at(0).name;
}

const std::string& TRTEngine::outputName() const
{
    return outputs_.at(0).name;
}

const nvinfer1::Dims& TRTEngine::inputDims() const
{
    return inputs_.at(0).dims;
}

const nvinfer1::Dims& TRTEngine::outputDims() const
{
    return outputs_.at(0).dims;
}

std::vector<TensorInfo> TRTEngine::inputs()
{
    return inputs_;
}

std::vector<TensorInfo> TRTEngine::outputs()
{
    return outputs_;
}

void TRTLogger::log(Severity severity, const char* msg) noexcept
{
    if (severity <= Severity::kWARNING)
    {
        std::cerr << msg << "\n";
    }
}

}