/**
 * Copyright 2021 Huawei Technologies Co., Ltd
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
#ifndef MINDSPORE_CCSRC_MINDDATA_DATASET_ENGINE_DATASETOPS_SOURCE_VIDEO_CLIPS_H_
#define MINDSPORE_CCSRC_MINDDATA_DATASET_ENGINE_DATASETOPS_SOURCE_VIDEO_CLIPS_H_
#ifndef _WIN32
#include <any>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "minddata/dataset/core/tensor.h"
#include "minddata/dataset/engine/datasetops/parallel_op.h"
#include "minddata/dataset/util/status.h"

namespace mindspore {
namespace dataset {
#ifdef ENABLE_PYTHON
namespace py = pybind11;
#endif

class VideoClips {
 public:
  /// Default clip length in frame to be used
  static const int32_t kClipsLengrthInFrame;
  /// Default frames between clips to be used
  static const int32_t kFramesBetweenClips;
  /// Default frame rate to be used
  static const int32_t kFrameRate;
  /// Default num workers to be used
  static const int32_t kNumWorkers;
  /// Default video width to be used
  static const int32_t kVideoWidth;
  /// Default video height to be used
  static const int32_t kVideoHeight;
  /// Default video min dimension to be used
  static const int32_t kVideoMinDimension;
  /// Default video max dimension to be used
  static const int32_t kVideoMaxDimension;
  /// Default audio samples to be used
  static const int32_t kAudioSamples;
  /// Default audio channels to be used
  static const int32_t kAudioChannels;

  std::vector<std::shared_ptr<Tensor>> clips_;
  std::vector<std::shared_ptr<Tensor>> resampling_idxs_;
  VideoClips() = default;

  VideoClips(const std::vector<std::string> &video_paths, int32_t clip_length_in_frames, int32_t frames_between_clips,
             int32_t frame_rate, const std::map<std::string, std::any> &precomputed_metadata, int32_t num_workers,
             int32_t video_width, int32_t video_height, int32_t video_min_dimension, int32_t video_max_dimension,
             int32_t audio_samples, int32_t audio_channels);

  ~VideoClips() = default;

  Status ComputeClipsForVideo(const std::shared_ptr<Tensor> &video_pts, int32_t num_frames, int32_t step, int32_t fps,
                              int32_t frame_rate, std::shared_ptr<Tensor> *clips, std::shared_ptr<Tensor> *idxs);
  /// \brief Compute all consecutive sequences of clips from video_pts.
  /// Always returns clips of size `num_frames`, meaning that the last
  /// few frames in a video can potentially be dropped.
  /// \param[in] num_frames The number of frmaes for the clip
  /// \param[in] step The distance between two clips
  /// \param[in] frame_rate The frame rate
  Status ComputeClips(int32_t num_frames, int32_t step, int32_t frame_rate);

  Status NumVideos(int32_t *num);

  Status NumClips(int32_t *num);

  Status GetClipLocation(int32_t idx, int32_t *video_idx, int32_t *clip_idx);

  /// \brief Gets a subclip from a list of videos.
  /// \param[in] idx Index of the subclip. Must be between 0 and num_clips().
  /// \param[out] video video tensor
  /// \param[out] audio audio tensor
  /// \param[out] info description info
  /// \param[out] video_idx index of the video in 'video_paths'
  Status GetClip(int32_t idx, std::shared_ptr<Tensor> *video, std::shared_ptr<Tensor> *audio,
                 std::map<std::string, int32_t> *info, int32_t *video_idx);

  static Status BuildFromVector(const std::vector<std::string> &video_paths, int32_t clip_length_in_frames,
                                int32_t frames_between_clips, int32_t frame_rate,
                                const std::map<std::string, std::any> &precomputed_metadata, int32_t num_workers,
                                int32_t video_width, int32_t video_height, int32_t video_min_dimension,
                                int32_t video_max_dimension, int32_t audio_samples, int32_t audio_channels,
                                std::shared_ptr<VideoClips> *video_clips);

 private:
  std::vector<std::string> video_paths_;
  int32_t clip_length_in_frames_;
  int32_t frames_between_clips_;
  std::vector<int32_t> cumulative_sizes_;
  std::vector<std::shared_ptr<Tensor>> video_pts_;
  std::vector<int32_t> video_fps_;
  int32_t frame_rate_;
  int32_t num_workers_;
  int32_t video_width_;
  int32_t video_height_;
  int32_t video_min_dimension_;
  int32_t video_max_dimension_;
  int32_t audio_samples_;
  int32_t audio_channels_;
  std::map<std::string, std::any> precomputed_metadata_;

  Status ResampleVideoIdx_(int64_t num_frames, int32_t original_fps, int32_t new_fps, std::vector<int64_t> *idxs);
  Status Unfold_(std::vector<int32_t> input, int32_t size, int32_t step, int32_t dilation = 1);
  Status ComputeFramePts_();
  Status InitFromMetadata_(const std::map<std::string, std::any> &metadata);
};
}  // namespace dataset
}  // namespace mindspore
#endif  // MINDSPORE_CCSRC_MINDDATA_DATASET_ENGINE_DATASETOPS_SOURCE_VIDEO_CLIPS_H_
#endif
