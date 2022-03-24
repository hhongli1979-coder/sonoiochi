/**
 * Copyright 2022 Huawei Technologies Co., Ltd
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
#include "include/dataset/datasets.h"
#include "minddata/dataset/engine/datasetops/source/sampler/uniform_clip_sampler.h"
#include "minddata/dataset/engine/datasetops/source/video_clips.h"
#include "utils/log_adapter.h"

using namespace mindspore::dataset;
using mindspore::dataset::VideoClips;
using mindspore::ExceptionType::NoExceptionType;
using mindspore::LogStream;
using mindspore::MsLogLevel::INFO;

class MindDataTestUniformClipSampler : public UT::Common {
 public:
  class DummyRandomAccessOp : public RandomAccessOp {
   public:
    explicit DummyRandomAccessOp(uint64_t num_rows) {
      // row count is in base class as protected member
      // GetNumRowsInDataset does not need an override, the default from base class is fine.
      num_rows_ = num_rows;
    }
  };
};

VideoClips InitVideoClips() {
  std::string datasets_root_path = "data/dataset";
  std::string video_path = datasets_root_path + "/testVideoClipsData/test.mp4";
  std::vector<std::string> video_paths;
  video_paths.emplace_back(video_path);
  video_paths.emplace_back(video_path);

  int clip_length_in_frames = 10;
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
  VideoClips vc =
    VideoClips(video_paths, clip_length_in_frames, frames_between_clips, frame_rate, precomputed_metadata, num_workers,
               video_width, video_height, video_min_dimension, video_max_dimension, audio_samples, audio_channels);
  return vc;
}

/// Feature: UniformClipSampler
/// Description: test UniformClipSampler in eager mode
/// Expectation: the returned result is as expected
TEST_F(MindDataTestUniformClipSampler, TestUniformClipSampler) {
  std::shared_ptr<VideoClips> vc = std::make_shared<VideoClips>(InitVideoClips());
  // calculate total_samples
  uint64_t total_samples = 0;
  int64_t max_clips_per_video = 1;
  for (auto iter_c = vc->clips.cbegin(); iter_c != vc->clips.cend(); iter_c++) {
    int64_t length = (*iter_c)->shape()[0];
    int64_t size = std::min(length, max_clips_per_video);
    total_samples += size;
  }
  std::vector<uint64_t> freq(total_samples, 0);

  // create sampler
  UniformClipSamplerRT m_sampler(vc, max_clips_per_video);
  DummyRandomAccessOp dummyRandomAccessOp(total_samples);
  m_sampler.HandshakeRandomAccessOp(&dummyRandomAccessOp);

  TensorRow row;
  std::vector<uint64_t> out;
  ASSERT_EQ(m_sampler.GetNextSample(&row), Status::OK());

  for (const auto &t : row) {
    for (auto it = t->begin<uint64_t>(); it != t->end<uint64_t>(); it++) {
      out.push_back(*it);
      freq[*it]++;
    }
  }
  ASSERT_EQ(total_samples, out.size());

  ASSERT_EQ(m_sampler.GetNextSample(&row), Status::OK());
  ASSERT_EQ(row.eoe(), true);
}

/// Feature: UniformClipSampler
/// Description: test UniformClipSampler with parameter equals zero in eager mode
/// Expectation: the returned result is as expected
TEST_F(MindDataTestUniformClipSampler, TestUniformClipSamplerAll) {
  std::shared_ptr<VideoClips> vc = std::make_shared<VideoClips>(InitVideoClips());
  // calculate total_samples
  uint64_t total_samples = 6;
  int64_t max_clips_per_video = 0;
  std::vector<uint64_t> freq(total_samples, 0);

  // create sampler
  UniformClipSamplerRT m_sampler(vc, max_clips_per_video);
  DummyRandomAccessOp dummyRandomAccessOp(total_samples);
  m_sampler.HandshakeRandomAccessOp(&dummyRandomAccessOp);

  TensorRow row;
  std::vector<uint64_t> out;
  ASSERT_EQ(m_sampler.GetNextSample(&row), Status::OK());

  Status rc = m_sampler.InitSampler();
  EXPECT_TRUE(rc.IsOk());
}

/// Feature: UniformClipSampler
/// Description: test UniformClipSampler with invalid input in eager mode
/// Expectation: the returned result is as expected
TEST_F(MindDataTestUniformClipSampler, TestUniformClipSamplerFail) {
  std::shared_ptr<VideoClips> vc = std::make_shared<VideoClips>(InitVideoClips());
  // calculate total_samples
  uint64_t total_samples = 0;
  int64_t max_clips_per_video = 10;
  for (auto iter_c = vc->clips.cbegin(); iter_c != vc->clips.cend(); iter_c++) {
    int64_t length = (*iter_c)->shape()[0];
    int64_t size = std::min(length, max_clips_per_video);
    total_samples += size;
  }
  std::vector<uint64_t> freq(total_samples, 0);
  // create sampler
  UniformClipSamplerRT m_sampler(vc, -10);
  DummyRandomAccessOp dummyRandomAccessOp(total_samples);
  m_sampler.HandshakeRandomAccessOp(&dummyRandomAccessOp);

  TensorRow row;
  ASSERT_EQ(row.eoe(), false);
}

/// Feature: UniformClipSampler
/// Description: test UniformClipSampler Reset in eager mode
/// Expectation: the returned result is as expected
TEST_F(MindDataTestUniformClipSampler, TestUniformClipSamplerReset) {
  std::shared_ptr<VideoClips> vc = std::make_shared<VideoClips>(InitVideoClips());
  // calculate total_samples
  uint64_t total_samples = 0;
  int64_t max_clips_per_video = 1;
  for (auto iter_c = vc->clips.cbegin(); iter_c != vc->clips.cend(); iter_c++) {
    int64_t length = (*iter_c)->shape()[0];
    int64_t size = std::min(length, max_clips_per_video);
    total_samples += size;
  }
  std::vector<uint64_t> freq(total_samples, 0);

  // create sampler
  UniformClipSamplerRT m_sampler(vc, max_clips_per_video);
  DummyRandomAccessOp dummyRandomAccessOp(total_samples);
  m_sampler.HandshakeRandomAccessOp(&dummyRandomAccessOp);

  TensorRow row;
  std::vector<uint64_t> out;
  ASSERT_EQ(m_sampler.GetNextSample(&row), Status::OK());

  for (const auto &t : row) {
    for (auto it = t->begin<uint64_t>(); it != t->end<uint64_t>(); it++) {
      out.push_back(*it);
      freq[*it]++;
    }
  }
  ASSERT_EQ(total_samples, out.size());

  ASSERT_EQ(m_sampler.GetNextSample(&row), Status::OK());
  ASSERT_EQ(row.eoe(), true);

  m_sampler.ResetSampler();
  out.clear();

  ASSERT_EQ(m_sampler.GetNextSample(&row), Status::OK());

  for (const auto &t : row) {
    for (auto it = t->begin<uint64_t>(); it != t->end<uint64_t>(); it++) {
      out.push_back(*it);
      freq[*it]++;
    }
  }
  ASSERT_EQ(total_samples, out.size());

  ASSERT_EQ(m_sampler.GetNextSample(&row), Status::OK());
  ASSERT_EQ(row.eoe(), true);
}