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
TEST_F(MindDataTestVideoClips, GetClipTest) {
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
