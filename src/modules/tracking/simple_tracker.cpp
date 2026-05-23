#include "rtcv/modules/tracking/simple_tracker.hpp"

#include <algorithm>
#include <cmath>
#include <utility>

namespace rtcv {

SimpleTracker::SimpleTracker(
    const int max_missed,
    const float min_iou,
    const float smoothing_alpha,
    const int history_size)
    : max_missed_(max_missed),
      min_iou_(min_iou),
      smoothing_alpha_(smoothing_alpha),
      history_size_(history_size) {}

std::string SimpleTracker::name() const { return "simple_tracker"; }

float SimpleTracker::iou(const cv::Rect2f& lhs, const cv::Rect2f& rhs) {
    const auto intersection = lhs & rhs;
    const float inter_area = intersection.area();
    if (inter_area <= 0.0F) {
        return 0.0F;
    }
    const float union_area = lhs.area() + rhs.area() - inter_area;
    return union_area > 0.0F ? inter_area / union_area : 0.0F;
}

void SimpleTracker::update_kinematics(
    TrackState& track,
    const cv::Point2f& new_center,
    const std::int64_t timestamp_ns) {
    if (!track.history.empty()) {
        const auto previous_center = track.history.back();
        const auto previous_velocity = track.velocity;
        const auto dt_seconds = track.last_timestamp_ns > 0
                                    ? static_cast<float>(
                                          std::max<std::int64_t>(1, timestamp_ns - track.last_timestamp_ns)) /
                                          1.0e9F
                                    : (1.0F / 60.0F);
        const auto displacement = new_center - previous_center;
        track.velocity = displacement * (1.0F / std::max(1.0e-3F, dt_seconds));
        track.acceleration = (track.velocity - previous_velocity) * (1.0F / std::max(1.0e-3F, dt_seconds));
    }

    track.history.push_back(new_center);
    while (static_cast<int>(track.history.size()) > history_size_) {
        track.history.pop_front();
    }
    track.last_timestamp_ns = timestamp_ns;
}

std::vector<TrackState> SimpleTracker::update(
    const FramePacket& frame,
    const std::vector<Detection>& detections) {
    for (auto& track : tracks_) {
        track.age += 1;
        track.missed += 1;
        track.confidence *= 0.94F;
    }

    struct CandidateMatch {
        int track_index {-1};
        int detection_index {-1};
        float score {0.0F};
    };

    std::vector<CandidateMatch> candidates;
    for (int track_index = 0; track_index < static_cast<int>(tracks_.size()); ++track_index) {
        for (int detection_index = 0; detection_index < static_cast<int>(detections.size());
             ++detection_index) {
            const float score = iou(tracks_[track_index].smoothed_bbox, detections[detection_index].bbox);
            if (score >= min_iou_) {
                candidates.push_back({track_index, detection_index, score});
            }
        }
    }

    std::sort(candidates.begin(), candidates.end(), [](const CandidateMatch& lhs, const CandidateMatch& rhs) {
        return lhs.score > rhs.score;
    });

    std::vector<bool> matched_tracks(tracks_.size(), false);
    std::vector<bool> matched_detections(detections.size(), false);

    for (const auto& candidate : candidates) {
        if (matched_tracks[candidate.track_index] || matched_detections[candidate.detection_index]) {
            continue;
        }

        auto& track = tracks_[candidate.track_index];
        const auto& detection = detections[candidate.detection_index];
        const auto center = detection.center();

        update_kinematics(track, center, frame.timestamp_ns);
        track.last_detection = detection;
        track.smoothed_bbox.x =
            (track.smoothed_bbox.x * (1.0F - smoothing_alpha_)) + (detection.bbox.x * smoothing_alpha_);
        track.smoothed_bbox.y =
            (track.smoothed_bbox.y * (1.0F - smoothing_alpha_)) + (detection.bbox.y * smoothing_alpha_);
        track.smoothed_bbox.width =
            (track.smoothed_bbox.width * (1.0F - smoothing_alpha_)) + (detection.bbox.width * smoothing_alpha_);
        track.smoothed_bbox.height =
            (track.smoothed_bbox.height * (1.0F - smoothing_alpha_)) + (detection.bbox.height * smoothing_alpha_);
        track.hits += 1;
        track.missed = 0;
        track.confirmed = track.hits >= 2;
        track.confidence = std::min(1.0F, (track.confidence * 0.5F) + (detection.confidence * 0.5F));

        matched_tracks[candidate.track_index] = true;
        matched_detections[candidate.detection_index] = true;
    }

    for (int detection_index = 0; detection_index < static_cast<int>(detections.size()); ++detection_index) {
        if (matched_detections[detection_index]) {
            continue;
        }

        TrackState track;
        track.track_id = next_track_id_++;
        track.last_detection = detections[detection_index];
        track.smoothed_bbox = detections[detection_index].bbox;
        track.hits = 1;
        track.age = 1;
        track.missed = 0;
        track.confirmed = false;
        track.confidence = detections[detection_index].confidence;
        update_kinematics(track, detections[detection_index].center(), frame.timestamp_ns);
        tracks_.push_back(std::move(track));
    }

    tracks_.erase(
        std::remove_if(
            tracks_.begin(),
            tracks_.end(),
            [&](const TrackState& track) { return track.missed > max_missed_; }),
        tracks_.end());
    return tracks_;
}

}  // namespace rtcv
