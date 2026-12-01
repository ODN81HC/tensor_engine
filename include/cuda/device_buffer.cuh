#pragma once

#include <cuda_runtime.h>
#include <cstddef>
#include <stdexcept>


namespace tensor_engine::cuda
{

template <typename T>
class DeviceBuffer
{

public:
    explicit DeviceBuffer(size_t size) : size_(size)
    {
        if (size_ > 0)
        {
            try
            {
                cudaMalloc(&data_, size_ * sizeof(T));
            }
            catch (const std::runtime_error& error)
            {
                throw std::runtime_error{error};
            }
            
        }
    }

    ~DeviceBuffer() noexcept
    {
        if (data_ != nullptr)
        {
            cudaFree(data_);
            data_ = nullptr;
        }
    }

    // Rule of 5, delete copy, implement custom move
    DeviceBuffer(const DeviceBuffer&) noexcept = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) noexcept = delete;
    
    DeviceBuffer(DeviceBuffer&& other) noexcept : data_(other.data_), size_(other.size_)
    {
        other.data_ = nullptr;
        other.size_ = 0;
    }

    DeviceBuffer& operator=(DeviceBuffer&& other) noexcept
    {
        if (this != &other)
        {
            if (data != nullptr && size_ != 0)
            {
                cudaFree(data_);
                data_ = nullptr;
                size_ = 0;
            }
            data_ = other.data_;
            size_ = other.size_;

            other.data_ = nullptr;
            other.size_ = 0;
        }
        return *this;
    }

    T* data() noexcept
    {
        return data_;
    }
    
    const T* data() const noexcept
    {
        return data_;
    }

    size_t size() const noexcept
    {
        return size_;
    }

    size_t bytes() const noexcept
    {
        return size_ * sizeof(T);
    }

    T& operator[](size_t idx)
    {
        if (idx >= size_) {
            throw std::out_of_range{"The index is out of range."};
        }
        return data_[idx];
    }
    const T& operator[](size_t idx) const
    {
        if (idx >= size_) {
            throw std::out_of_range{"The index is out of range."};
        }
        return data_[idx];
    }

private:
    T* data_{nullptr};
    size_t size_{0};

};

} // namespace tensor_engine::cuda