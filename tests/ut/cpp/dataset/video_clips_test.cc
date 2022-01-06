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
#include "common/common.h"
#include "include/api/types.h"
#include "utils/log_adapter.h"

#include "minddata/dataset/include/dataset/datasets.h"
#include "minddata/dataset/engine/datasetops/source/video_clips.h"

using namespace mindspore::dataset;
using mindspore::LogStream;
using mindspore::dataset::VideoClips;
using mindspore::ExceptionType::NoExceptionType;
using mindspore::MsLogLevel::INFO;
using namespace std;

class MindDataTestVideoClips : public UT::DatasetOpTesting {
  protected:
};

/// Feature VideoClips
/// Description: test GetClip
/// Expectation: the returned result is as expected
TEST_F(MindDataTestVideoClips, TestGetClip) {
  std::string video_path = datasets_root_path_ + "/testVideoClipsData/test.mp4";
  std::vector<std::string> video_paths;
  video_paths.emplace_back(video_path);
  int clip_length_in_frames = 5;
  int frames_between_clips = 1;
  int frame_rate = 30;
  std::map<std::string, std::any> precomputed_metadata = {};
  int num_workers = 1;
  int video_width = 0;
  int video_height = 0;
  int video_min_dimension = 0;
  int video_max_dimension = 0;
  int audio_samples = 0;
  int audio_channels = 0;
  std::shared_ptr<VideoClips> vc = std::make_shared<VideoClips>(video_paths, clip_length_in_frames,
                                                                frames_between_clips, frame_rate, precomputed_metadata,
                                                                num_workers, video_width, video_height,
                                                                video_min_dimension, video_max_dimension,
                                                                audio_samples, audio_channels);
  int64_t clips_num = 0;
  ASSERT_OK(vc->NumClips(&clips_num));
  int64_t video_idx = 0;
  std::shared_ptr<Tensor> video;
  std::shared_ptr<Tensor> audio;
  std::map<std::string, int32_t> info;
  for (int i = 0; i < clips_num; i++) {
    ASSERT_OK(vc->GetClip(i, &video, &audio, &info, &video_idx));    
  }
}

/// Feature VideoClips
/// Description: test NumClips
/// Expectation: the returned result is as expected
TEST_F(MindDataTestVideoClips, TestNumClips) {
  std::string video_path = datasets_root_path_ + "/testVideoClipsData/test.mp4";
  std::vector<std::string> video_paths;
  video_paths.emplace_back(video_path);
  int clip_length_in_frames = 10;
  int frames_between_clips = 3;
  int frame_rate = 0;
  std::map<std::string, std::any> precomputed_metadata = {};
  int num_workers = 1;
  int video_width = 240;
  int video_height = 240;
  int video_min_dimension = 0;
  int video_max_dimension = 0;
  int audio_samples = 0;
  int audio_channels = 0;
  std::shared_ptr<VideoClips> vc = std::make_shared<VideoClips>(video_paths, clip_length_in_frames,
                                                                frames_between_clips, frame_rate, precomputed_metadata,
                                                                num_workers, video_width, video_height,
                                                                video_min_dimension, video_max_dimension,
                                                                audio_samples, audio_channels);
  int64_t clips_num = 0;
  ASSERT_OK(vc->NumClips(&clips_num));
  int64_t expected_num = 5;
  EXPECT_EQ(clips_num, expected_num);
}

/// Feature VideoClips
/// Description: test NumVideos
/// Expectation: the returned result is as expected
TEST_F(MindDataTestVideoClips, TestNumVideos) {
  std::string video_path = datasets_root_path_ + "/testVideoClipsData/test.mp4";
  std::vector<std::string> video_paths;
  video_paths.emplace_back(video_path);
  int clip_length_in_frames = 10;
  int frames_between_clips = 3;
  int frame_rate = 0;
  std::map<std::string, std::any> precomputed_metadata = {};
  int num_workers = 1;
  int video_width = 480;
  int video_height = 640;
  int video_min_dimension = 0;
  int video_max_dimension = 0;
  int audio_samples = 0;
  int audio_channels = 0;
  std::shared_ptr<VideoClips> vc = std::make_shared<VideoClips>(video_paths, clip_length_in_frames,
                                                                frames_between_clips, frame_rate, precomputed_metadata,
                                                                num_workers, video_width, video_height,
                                                                video_min_dimension, video_max_dimension,
                                                                audio_samples, audio_channels);
  int64_t videos_num = 0;
  ASSERT_OK(vc->NumVideos(&videos_num));
  int64_t expected_num = 1;
  EXPECT_EQ(videos_num, expected_num);
}

/// Feature VideoClips
/// Description: test SubSet
/// Expectation: the returned result is as expected
TEST_F(MindDataTestVideoClips, TestSubSet) {
  std::string video_path = datasets_root_path_ + "/testVideoClipsData/test.mp4";
  std::vector<std::string> video_paths;
  video_paths.emplace_back(video_path);
  int clip_length_in_frames = 10;
  int frames_between_clips = 3;
  int frame_rate = 0;
  std::map<std::string, std::any> precomputed_metadata = {};
  int num_workers = 1;
  int video_width = 240;
  int video_height = 240;
  int video_min_dimension = 0;
  int video_max_dimension = 0;
  int audio_samples = 11470;
  int audio_channels = 2;
  std::shared_ptr<VideoClips> vc = std::make_shared<VideoClips>(video_paths, clip_length_in_frames,
                                                                frames_between_clips, frame_rate, precomputed_metadata,
                                                                num_workers, video_width, video_height,
                                                                video_min_dimension, video_max_dimension,
                                                                audio_samples, audio_channels);
  std::vector<int64_t> indices({0});
  std::shared_ptr<VideoClips> sub_video_clips;
  ASSERT_OK(vc->SubSet(indices, &sub_video_clips));
  EXPECT_NE(sub_video_clips, nullptr);
}

/// Feature VideoClips
/// Description: test GetClipLocation
/// Expectation: the returned result is as expected
TEST_F(MindDataTestVideoClips, TestGetClipLocation) {
  std::vector<std::string> video_paths;
  std::string video_path = datasets_root_path_ + "/testVideoClipsData/test.mp4";
  video_paths.emplace_back(video_path);
  int clip_length_in_frames = 1;
  int frames_between_clips = 1;
  int frame_rate = 0;
  std::map<std::string, std::any> precomputed_metadata = {};
  int num_workers = 1;
  int video_width = 240;
  int video_height = 240;
  int video_min_dimension = 0;
  int video_max_dimension = 0;
  int audio_samples = 11470;
  int audio_channels = 2;
  std::shared_ptr<VideoClips> vc = std::make_shared<VideoClips>(video_paths, clip_length_in_frames,
                                                                frames_between_clips, frame_rate, precomputed_metadata,
                                                                num_workers, video_width, video_height,
                                                                video_min_dimension, video_max_dimension,
                                                                audio_samples, audio_channels);
  int64_t video_idx = 0;
  int64_t clip_idx = 0;
  ASSERT_OK(vc->GetClipLocation(3, &video_idx, &clip_idx));
  EXPECT_EQ(video_idx, 0);
  EXPECT_EQ(clip_idx, 3);
}

/// Feature VideoClips
/// Description: test ComputeClipsForVideo
/// Expectation: the returned result is as expected
TEST_F(MindDataTestVideoClips, TestComputeClipsForVideo) {
  std::vector<int64_t> pts_vec = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9};
  std::shared_ptr<Tensor> pts;
  ASSERT_OK(Tensor::CreateFromVector(pts_vec, &pts));
  std::shared_ptr<Tensor> clips;
  std::shared_ptr<Tensor> idxs;
  ASSERT_OK(VideoClips::ComputeClipsForVideo(pts, 2, 1, 0, 0, &clips, &idxs));
  TensorShape shape = TensorShape({9, 2});
  EXPECT_EQ(clips->shape(), shape);
  EXPECT_EQ(idxs->shape(), shape);
}
