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

  /// \brief Constructor
  /// \param[in] video_paths The video path list
  /// \param[in] clip_length_in_frames The frame number in clip
  /// \param[in] frames_between_clips The frame number between clips
  /// \param[in] frame_rate Resample frame rate
  /// \param[in] precomputed_metadata The premuted metadata of videos
  /// \param[in] num_workers The thread number for load video files
  /// \param[in] video_width Destination video width
  /// \param[in] video_height Destination video height
  /// \param[in] video_min_dimension The min dimension of video, determine the minimum dimension of the video, when
  ///     the `video_height` and `video_width` are 0
  /// \param[in] video_max_dimension The max dimension of video, determine the maxmum dimension of the video, when
  ///     the `video_height` and `video_width` are 0
  /// \param[in] audio_samples Destination audio frame rate
  /// \param[in] audio_channels Destination audio channels
  VideoClips(const std::vector<std::string> &video_paths, int32_t clip_length_in_frames, int32_t frames_between_clips,
             int32_t frame_rate, const std::map<std::string, std::any> &precomputed_metadata, int32_t num_workers,
             int32_t video_width, int32_t video_height, int32_t video_min_dimension, int32_t video_max_dimension,
             int32_t audio_samples, int32_t audio_channels);

  /// \brief Destructor.
  ~VideoClips() = default;

  /// \brief Compute clips of single video
  /// \param[in] video_pts The pts of video
  /// \param[in] num_frames The number of frames for the clip
  /// \param[in] step The distance between two clips
  /// \param[in] fps The original frame rate of video
  /// \param[in] frame_rate The new frame rate
  /// \param[out] clips Clips of the video
  /// \param[out] idxs Idxs of pts index
  static Status ComputeClipsForVideo(const std::shared_ptr<Tensor> &video_pts, int32_t num_frames, int32_t step,
                                     int32_t fps, int32_t frame_rate, std::shared_ptr<Tensor> *clips,
                                     std::shared_ptr<Tensor> *idxs);

  /// \brief Compute all consecutive sequences of clips from video_pts.
  ///     Always returns clips of size `num_frames`, meaning that the last
  ///     few frames in a video can potentially be dropped.
  /// \param[in] num_frames The number of frames for the clip
  /// \param[in] step The distance between two clips
  /// \param[in] frame_rate The frame rate
  void ComputeClips(int32_t num_frames, int32_t step, int32_t frame_rate);

  /// \brief Compute video num
  /// \param[out] num The number of video
  Status NumVideos(int64_t *num);

  /// \brief Compute clips num
  /// \param[out] num The number of clip
  Status NumClips(int64_t *num);

  /// \brief Compute video index and clip index in video by clip index
  /// \param[in] idx The clip index
  /// \param[out] video_idx The video index
  /// \param[out] clip_idx The clip index in video
  Status GetClipLocation(int64_t idx, int64_t *video_idx, int64_t *clip_idx);

  /// \brief Gets a subclip from a list of videos.
  /// \param[in] idx Index of the subclip. Must be between 0 and NumClips().
  /// \param[out] video video tensor
  /// \param[out] audio audio tensor
  /// \param[out] info description info
  /// \param[out] video_idx index of the video in 'video_paths'
  Status GetClip(int64_t idx, std::shared_ptr<Tensor> *video, std::shared_ptr<Tensor> *audio,
                 std::map<std::string, int32_t> *info, int64_t *video_idx);

  /// \brief Build video_clips from a sub set of videos
  /// \param[in] indices Index of the subset. Must be between 0 and NumVideos()
  /// \param[out] video_clips Video_clips construct from sub set
  Status SubSet(const std::vector<int64_t> &indices, std::shared_ptr<VideoClips> *video_clips);

  std::vector<std::shared_ptr<Tensor>> clips;
  std::vector<std::shared_ptr<Tensor>> resampling_idxs;

 private:
  /// \brief Resample frame index
  /// \param[in] num_frames The total frame number
  /// \param[in] original_fps The original frame rate
  /// \param[in] new_fps The new frame rate
  /// \param[out] idxs Resampled frame index
  static Status ResampleVideoIdx(int64_t num_frames, int32_t original_fps, int32_t new_fps, std::vector<int64_t> *idxs);

  /// \brief Compute pts of videos
  void ComputeFramePts();

  /// \brief Initialize video_clips from metadata
  /// \param[in] metadata The metadata of videos
  void InitFromMetadata(const std::map<std::string, std::any> &metadata);

  std::vector<std::string> video_paths_;
  int32_t clip_length_in_frames_;
  int32_t frames_between_clips_;
  std::vector<int64_t> cumulative_sizes_;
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
  std::vector<bool> has_pts_;
};
}  // namespace dataset
}  // namespace mindspore
#endif  // MINDSPORE_CCSRC_MINDDATA_DATASET_ENGINE_DATASETOPS_SOURCE_VIDEO_CLIPS_H_
