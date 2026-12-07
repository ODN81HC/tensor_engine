#pragma once

#include <cuda_runtime.h>
#include <cstdint>

#include <opencv2/core.hpp>

namespace vision
{

// Define Detection struct to store YOLO outputs
struct Detection
{
    float x1;
    float y1;
    float x2;
    float y2;
    float score;
    int class_id;
};

// For AnimeGANv3
void launchPreProcessing(const uint8_t* d_in, float* d_out, int in_width, int in_height, int out_width, int out_height, cudaStream_t stream);
void launchPostProcessing(const float* d_in, uint8_t* d_out, int width, int height, cudaStream_t stream);

// For YOLOv8
void launchYoloPreProcessing(const uint8_t* d_in, float* d_out, int in_width, int in_height, int out_width, int out_height, cudaStream_t stream);
void launchYoloPostProcessing(const float* d_raw_out,
                            Detection* d_detections,
                            int* d_det_count,
                            int num_boxes,
                            int num_classes,
                            int in_width, int in_height,
                            int out_width, int out_height,
                            float conf_threshold,
                            int max_detections,
                            cudaStream_t stream);
void launchYoloNms(const Detection* d_detections, const int* d_det_count, Detection* d_final_detections, int* d_final_count, int max_detections, float nms_threshold, cudaStream_t stream);

} // namespace vision