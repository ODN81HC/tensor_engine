#include "camera_stream_pipeline.hpp"
#include "anime_stream_pipeline.hpp"
#include "yolo_stream_pipeline.hpp"
#include "vision_kernels.cuh"

#include <iostream>
#include <opencv2/core.hpp>
#include <opencv2/videoio.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/highgui.hpp>


using namespace tensor_engine::cuda;

int main()
{
    constexpr int esc_key = 27;
    // Open laptop webcam (0) and remote webcam (4)
    cv::VideoCapture cap_0(0);
    cv::VideoCapture cap_4(4);

    int width_cap_0 = 0;
    int height_cap_0 = 0;
    int width_cap_4 = 0;
    int height_cap_4 = 0;

    // Verify if webcams are working and query frame width and height
    if (!cap_0.isOpened())
    {
        std::cerr << "Cannot open laptop webcam!\n";
        return 1;
    }
    else
    {
        width_cap_0 = static_cast<int>(cap_0.get(cv::CAP_PROP_FRAME_WIDTH));
        height_cap_0 = static_cast<int>(cap_0.get(cv::CAP_PROP_FRAME_HEIGHT));
    }

    if (!cap_4.isOpened())
    {
        std::cerr << "Cannot open remote webcam!\n";
        return 1;
    }
    else
    {
        width_cap_4 = static_cast<int>(cap_4.get(cv::CAP_PROP_FRAME_WIDTH));
        height_cap_4 = static_cast<int>(cap_4.get(cv::CAP_PROP_FRAME_HEIGHT));
    }

    std::string anime_engine_path = "/home/tonan/study/cpp_study/tensor_engine/models/animeganv3.engine";
    std::string yolov8_engine_path = "/home/tonan/study/cpp_study/tensor_engine/models/yolov8n.engine";
    vision::AnimeStreamPipeline camera_stream_pipeline_0(width_cap_0, height_cap_0, anime_engine_path);
    vision::YoloStreamPipeline camera_stream_pipeline_4(width_cap_4, height_cap_4, yolov8_engine_path);

    cv::Mat frame_0; 
    cv::Mat frame_4;
    while (cap_0.read(frame_0) && cap_4.read(frame_4))
    {
        camera_stream_pipeline_0.submit_async(frame_0);
        camera_stream_pipeline_4.submit_async(frame_4);
        // Process and get output frame to CPU
        const cv::Mat mat_out_0 = camera_stream_pipeline_0.sync_and_get_frame();
        // Write GPU time in mat_out_0
        cv::putText(mat_out_0, cv::format("%.4f ms", camera_stream_pipeline_0.lastGPUTimeMs()), cv::Point(0, 20), cv::FONT_HERSHEY_SIMPLEX, 1, cv::Scalar(125, 125, 125), 2, cv::LINE_AA);
        
        std::vector<vision::Detection> yolo_detections = camera_stream_pipeline_4.sync_and_get_detections();
        for (vision::Detection det : yolo_detections)
        {
            // Write the detection to OpenCV
            cv::rectangle(frame_4, cv::Point(det.x1, det.y1), cv::Point(det.x2, det.y2), cv::Scalar(125, 125, 0), 2);
            cv::putText(frame_4, std::to_string(det.score), cv::Point(det.x2, det.y1), cv::FONT_HERSHEY_SIMPLEX, 1, cv::Scalar(125, 125, 0), 2, cv::LINE_AA);
        }
        cv::putText(frame_4, cv::format("%.4f ms", camera_stream_pipeline_4.lastGPUTimeMs()), cv::Point(0, 20), cv::FONT_HERSHEY_SIMPLEX, 1, cv::Scalar(125, 125, 0), 2, cv::LINE_AA);
        
        cv::imshow("Anime GAN GPU stream", mat_out_0);
        cv::imshow("YOLO stream", frame_4);

        // // Stitch them horizontally
        // if (height_cap_0 != height_cap_4 || width_cap_0 != width_cap_4)
        // {
        //     // Resize cap_4 to the same size as cap_0
        //     cv::resize(mat_out_4, mat_out_4, cv::Size(width_cap_0, height_cap_0));
        // }
        // const cv::Mat side_by_side = cv::Mat(height_cap_0, width_cap_0 * 2, CV_8UC1);
        // cv::hconcat(mat_out_0, mat_out_4, side_by_side);
        // cv::imshow("Dual camera GPU stream", side_by_side);

        if (cv::waitKey(1) == esc_key)
        {
            break;
        }
    }
    return 0;
}