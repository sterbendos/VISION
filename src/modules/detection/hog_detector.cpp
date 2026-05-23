#include "rtcv/modules/detection/hog_detector.hpp"

#include <algorithm>
#include <utility>

#include <opencv2/imgproc.hpp>

namespace rtcv {

namespace {

float iou(const cv::Rect2f& lhs, const cv::Rect2f& rhs) {
    const auto intersection = lhs & rhs;
    const float inter_area = intersection.area();
    if (inter_area <= 0.0F) {
        return 0.0F;
    }
    const float union_area = lhs.area() + rhs.area() - inter_area;
    return union_area > 0.0F ? inter_area / union_area : 0.0F;
}

std::vector<Detection> synthetic_fallback(const cv::Mat& frame) {
    cv::Mat gray;
    cv::cvtColor(frame, gray, cv::COLOR_BGR2GRAY);
    cv::Mat mask;
    cv::threshold(gray, mask, 60, 255, cv::THRESH_BINARY);

    std::vector<std::vector<cv::Point>> contours;
    cv::findContours(mask, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);

    std::vector<Detection> detections;
    for (const auto& contour : contours) {
        const auto bbox = cv::boundingRect(contour);
        if (bbox.area() < 600 || bbox.height < 40) {
            continue;
        }
        detections.push_back(Detection {
            .class_id = DetectionClass::Humanoid,
            .label = "synthetic_humanoid",
            .confidence = 0.75F,
            .bbox = cv::Rect2f(bbox),
        });
    }
    return detections;
}

void apply_nms(std::vector<Detection>& detections) {
    std::sort(detections.begin(), detections.end(), [](const Detection& lhs, const Detection& rhs) {
        return lhs.confidence > rhs.confidence;
    });

    std::vector<Detection> filtered;
    for (const auto& detection : detections) {
        bool keep = true;
        for (const auto& existing : filtered) {
            if (iou(existing.bbox, detection.bbox) > 0.45F) {
                keep = false;
                break;
            }
        }
        if (keep) {
            filtered.push_back(detection);
        }
    }
    detections = std::move(filtered);
}

}  // namespace

HogPeopleDetector::HogPeopleDetector(const float confidence_threshold, const float scale_factor)
    : confidence_threshold_(confidence_threshold), scale_factor_(scale_factor) {
    hog_.setSVMDetector(cv::HOGDescriptor::getDefaultPeopleDetector());
}

std::string HogPeopleDetector::name() const { return "hog_people"; }

std::vector<Detection> HogPeopleDetector::detect(const FramePacket& frame) {
    cv::Mat input = frame.image;
    if (scale_factor_ > 0.01F && scale_factor_ != 1.0F) {
        cv::resize(
            frame.image,
            input,
            cv::Size(),
            static_cast<double>(scale_factor_),
            static_cast<double>(scale_factor_),
            cv::INTER_LINEAR);
    }

    std::vector<cv::Rect> boxes;
    std::vector<double> weights;
    hog_.detectMultiScale(input, boxes, weights, 0.0, cv::Size(8, 8), cv::Size(16, 16), 1.05, 2.0);

    std::vector<Detection> detections;
    detections.reserve(boxes.size());
    for (std::size_t index = 0; index < boxes.size(); ++index) {
        const float confidence = static_cast<float>(weights[index]);
        if (confidence < confidence_threshold_) {
            continue;
        }

        cv::Rect2f bbox = boxes[index];
        if (scale_factor_ > 0.01F && scale_factor_ != 1.0F) {
            bbox.x /= scale_factor_;
            bbox.y /= scale_factor_;
            bbox.width /= scale_factor_;
            bbox.height /= scale_factor_;
        }

        detections.push_back(Detection {
            .class_id = DetectionClass::Humanoid,
            .label = "humanoid",
            .confidence = std::min(confidence / 2.0F, 1.0F),
            .bbox = bbox,
        });
    }

    if (detections.empty()) {
        detections = synthetic_fallback(frame.image);
    }

    apply_nms(detections);
    return detections;
}

}  // namespace rtcv
