#include "vision_kernels.cuh"

namespace vision
{
// IoU math helper
__device__ float computeIoU(const Detection& a, const Detection& b)
{
    // Get the intersection points
    float x_left = fmaxf(a.x1, b.x1);
    float y_top = fmaxf(a.y1, b.y1);
    float x_right = fminf(a.x2, b.x2);
    float y_bottom = fminf(a.y2, b.y2);
    // Intersection area
    float intersection_area = fmaxf(0.0F, x_right - x_left) * fmaxf(0.0F, y_bottom - y_top);
    // Union area
    float union_area = (a.x2 - a.x1)*(a.y2 - a.y1) + (b.x2 - b.x1)*(b.y2 - b.y1) - intersection_area;
    // IoU
    return union_area > 0.0F ? (intersection_area / union_area) : 0.0F;
}

__global__ void yolo_nms_kernel(const Detection* d_detections, const int* d_det_count, Detection* d_final_detections, int* d_final_count, int max_detections, float nms_threshold)
{
    int thread_idx = blockIdx.x * blockDim.x + threadIdx.x;

    int count = min(*d_det_count, max_detections);
    if (thread_idx >= count) return;
    else
    {
        for (int j = 0; j < count; ++j)
        {
            if (thread_idx != j && d_detections[j].class_id == d_detections[thread_idx].class_id)
            {
                bool higher_priority = (d_detections[j].score > d_detections[thread_idx].score) ||
                       (d_detections[j].score == d_detections[thread_idx].score && j < thread_idx);

                if (higher_priority && computeIoU(d_detections[thread_idx], d_detections[j]) > nms_threshold) return;
            }
        }
        int slot = atomicAdd(d_final_count, 1);
        if (slot < max_detections)
        {
            d_final_detections[slot] = d_detections[thread_idx];
        }
    }
}

// preprocessing kernel: resize, switch B->G, value range [-1.0F, 1.0F]
__global__ void preprocessing_kernel(const uint8_t* d_in, float* d_out, int in_width, int in_height, int out_width, int out_height)
{   
    // Output [1, W, H, 3] interleaved (meaning B G R B G R B G R...)
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < out_height && col < out_width)
    {
        int out_pixel_idx = row * out_width + col;

        float src_x = fminf(fmaxf((col + 0.5F) * (static_cast<float>(in_width) / out_width) - 0.5F, 0.0F), in_width - 1.0F);
        float src_y = fminf(fmaxf((row + 0.5F) * (static_cast<float>(in_height) / out_height) - 0.5F, 0.0F), in_height - 1.0F);

        // Sample 4 neighbor pixels
        int x0 = static_cast<int>(floorf(src_x));
        int x1 = min(x0 + 1, in_width - 1);
        int y0 = static_cast<int>(floorf(src_y));
        int y1 = min(y0 + 1, in_height - 1);

        // Compute bilinear weights
        float alpha = src_x - static_cast<float>(x0);
        float beta = src_y - static_cast<float>(y0);

        for (int i = 0; i < 3; ++i)
        {
            int switch_B_to_R = 2 - i;
            // Bilinear interpolation with swap B-> R on the fly
            float horizontal_top_blend = (1.0F - alpha) * d_in[(y0 * in_width + x0) * 3 + switch_B_to_R] + alpha * d_in[(y0 * in_width + x1) * 3 + switch_B_to_R];
            float horizontal_bottom_blend = (1.0F - alpha) * d_in[(y1 * in_width + x0) * 3 + switch_B_to_R] + alpha * d_in[(y1 * in_width + x1) * 3 + switch_B_to_R];

            float final_value = (1.0F - beta) * horizontal_top_blend + beta * horizontal_bottom_blend;

            // Normalize value
            d_out[out_pixel_idx * 3 + i] = (final_value / 127.5F) - 1.0F;
        }
    }
}

__global__ void postprocessing_kernel(const float* d_in, uint8_t* d_out, int width, int height)
{
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < height && col < width)
    {
        int out_pixel_idx = row * width + col;
        for (int i = 0; i < 3; ++i)
        {
            int switch_R_to_B = 2 - i;
            d_out[out_pixel_idx * 3 + switch_R_to_B] = static_cast<uint8_t>(fminf(fmaxf((d_in[out_pixel_idx * 3 + i] + 1.0F) * 127.5F, 0.0F), 255.0F));
        }
    }
}

__global__ void yolopreprocessing_kernel(const uint8_t* d_in, float* d_out, int in_width, int in_height, int out_width, int out_height)
{   
    // YOLO [1, 3, W, H] planar (meaning that all red, all green, all blue at once)
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < out_height && col < out_width)
    {
        int output_pixel_index = row * out_width + col;

        float scale = fminf(static_cast<float>(out_width)/ in_width, static_cast<float>(out_height)/ in_height);

        int new_w = static_cast<int>(roundf(in_width * scale));
        int new_h = static_cast<int>(roundf(in_height * scale));

        // Padding
        int pad_x = static_cast<int>((out_width - new_w)/ 2);
        int pad_y = static_cast<int>((out_height - new_h)/ 2);

        // Gray value to pad
        float gray_value = 114.0F / 255.0F;

        // Calculate alpha and beta for bilinar interpolation
        float src_x = fminf(fmaxf(((col - pad_x) + 0.5F) / scale - 0.5F, 0.0F), in_width - 1.0F);
        float src_y = fminf(fmaxf(((row - pad_y) + 0.5F) / scale - 0.5F, 0.0F), in_height - 1.0F);

        // Sample 4 neighbor pixels
        int x0 = static_cast<int>(floorf(src_x));
        int x1 = min(x0 + 1, in_width - 1);
        int y0 = static_cast<int>(floorf(src_y));
        int y1 = min(y0 + 1, in_height - 1);

        // Compute bilinear weights
        float alpha = src_x - static_cast<float>(x0);
        float beta = src_y - static_cast<float>(y0);

        for (int c = 0; c < 3; ++c)
        {
            // If the index is outside of the centered image, pad them in 3 planes
            if (col < pad_x || col >= pad_x + new_w || row < pad_y || row >= pad_y + new_h)
            {
                // Pad with gray values
                d_out[c * (out_width * out_height) + output_pixel_index] = gray_value;
            }
            else // Compute the src_x, y and run bilinear interpolation + BGR -> RGB swap, normalize with 
            {
                int switch_B_to_R = 2 - c;
                // Bilinear interpolation with swap B-> R on the fly
                float horizontal_top_blend = (1.0F - alpha) * d_in[(y0 * in_width + x0) * 3 + switch_B_to_R] + alpha * d_in[(y0 * in_width + x1) * 3 + switch_B_to_R];
                float horizontal_bottom_blend = (1.0F - alpha) * d_in[(y1 * in_width + x0) * 3 + switch_B_to_R] + alpha * d_in[(y1 * in_width + x1) * 3 + switch_B_to_R];
                float final_value = (1.0F - beta) * horizontal_top_blend + beta * horizontal_bottom_blend;
                // Write to NCHW plane
                d_out[c * (out_width * out_height) + output_pixel_index] = final_value / 255.0F;
            }
        }
    }
}

__global__ void yolopostprocessing_kernel(const float* d_raw_out, Detection* d_detections, int* d_det_count, int num_boxes, int num_classes, int in_width, int in_height, int out_width, int out_height, float conf_threshold, int max_detections)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= num_boxes) return;
    else
    {
        float max_score = 0.0F;
        int best_class_id = -1;
        // Loop over classes
        for (int c = 0; c < num_classes; ++c)
        {
            float score = d_raw_out[(4 + c) * num_boxes + idx];
            if (score > max_score)
            {
                max_score = score;
                best_class_id = c;
            }
        }
        if (max_score < conf_threshold) return;
        else // convert back to webcam dimensions
        {
            // First 4 rows are center_x, center_y, w, h
            float cx = d_raw_out[0 * num_boxes + idx];
            float cy = d_raw_out[1 * num_boxes + idx];
            float w = d_raw_out[2 * num_boxes + idx];
            float h = d_raw_out[3 * num_boxes + idx];

            float scale = fminf(static_cast<float>(out_width)/ in_width, static_cast<float>(out_height)/ in_height);

            float new_w = roundf(in_width * scale);
            float new_h = roundf(in_height * scale);

            // Padding
            float pad_x = (out_width - new_w) / 2.0F;
            float pad_y = (out_height - new_h) / 2.0F;

            // Undo letterbox + convert center-w-h to corners
            float x1 = fminf(fmaxf(((cx - 0.5F * w) - pad_x) / scale, 0.0F), in_width - 1.0F);
            float y1 = fminf(fmaxf(((cy - 0.5F * h) - pad_y) / scale, 0.0F), in_height - 1.0F);
            float x2 = fminf(fmaxf(((cx + 0.5F * w) - pad_x) / scale, 0.0F), in_width - 1.0F);
            float y2 = fminf(fmaxf(((cy + 0.5F * h) - pad_y) / scale, 0.0F), in_height - 1.0F);
            // atomicAdd() to avoid race condition
            int slot = atomicAdd(d_det_count, 1);
            if (slot < max_detections)
            {
                d_detections[slot] = {x1, y1, x2, y2, max_score, best_class_id};
            }
        }
    }
}

void launchPreProcessing(const uint8_t* d_in, float* d_out, int in_width, int in_height, int out_width, int out_height, cudaStream_t stream)
{
    dim3 block_dim(16, 16);
    dim3 grid_dim(
        static_cast<unsigned int>((out_width + block_dim.x - 1) / block_dim.x),
        static_cast<unsigned int>((out_height + block_dim.y - 1) / block_dim.y));

    preprocessing_kernel<<<grid_dim, block_dim, 0, stream>>>(d_in, d_out, in_width, in_height, out_width, out_height);
}

void launchPostProcessing(const float* d_in, uint8_t* d_out, int width, int height, cudaStream_t stream)
{
    dim3 block_dim(16, 16);
    dim3 grid_dim(
        static_cast<unsigned int>((width + block_dim.x - 1) / block_dim.x),
        static_cast<unsigned int>((height + block_dim.y - 1) / block_dim.y));

    postprocessing_kernel<<<grid_dim, block_dim, 0, stream>>>(d_in, d_out, width, height);
}

void launchYoloPreProcessing(const uint8_t* d_in, float* d_out, int in_width, int in_height, int out_width, int out_height, cudaStream_t stream)
{
    dim3 block_dim(16, 16);
    dim3 grid_dim(
        static_cast<unsigned int>((out_width + block_dim.x - 1) / block_dim.x),
        static_cast<unsigned int>((out_height + block_dim.y - 1) / block_dim.y));

    yolopreprocessing_kernel<<<grid_dim, block_dim, 0, stream>>>(d_in, d_out, in_width, in_height, out_width, out_height);
}

void launchYoloPostProcessing(const float* d_raw_out,
                            Detection* d_detections,
                            int* d_det_count,
                            int num_boxes,
                            int num_classes,
                            int in_width, int in_height,
                            int out_width, int out_height,
                            float conf_threshold,
                            int max_detections,
                            cudaStream_t stream)
{
    int block_size = 256;
    int grid_size = static_cast<int>((num_boxes + block_size - 1) / block_size);

    // Zero out d_det_count before launching the kernel
    cudaMemsetAsync(d_det_count, 0, sizeof(int), stream);

    yolopostprocessing_kernel<<<grid_size, block_size, 0, stream>>>(d_raw_out, d_detections, d_det_count, num_boxes, 
                                                                    num_classes, in_width, in_height, out_width, 
                                                                    out_height, conf_threshold, max_detections);
}

void launchYoloNms(const Detection* d_detections, const int* d_det_count, Detection* d_final_detections, int* d_final_count, int max_detections, float nms_threshold, cudaStream_t stream)
{
    int block_size = 256;
    int grid_size = static_cast<int>((max_detections + 255) / 256);
    // Zero out d_final_count_ before launching the kernel
    cudaMemsetAsync(d_final_count, 0, sizeof(int), stream);
    yolo_nms_kernel<<<grid_size, block_size, 0, stream>>>(d_detections, d_det_count, d_final_detections, d_final_count, max_detections, nms_threshold);
}

} // namespace vision