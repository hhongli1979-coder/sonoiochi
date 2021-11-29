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
#ifndef _WIN32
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

class VideoClipsTest : public UT::DatasetOpTesting {
  public:
    void SetUp() override { DatasetOpTesting::SetUp(); }
};

/// Feature GetClip
/// Description: test GetClip in eager mode
/// Expectation: the returned result is as expected
TEST_F(VideoClipsTest, TestGetClip) {
  std::string video_path = datasets_root_path_ + "/testVideoClipsData/test.mp4";
  std::vector<std::string> video_paths;
  video_paths.emplace_back(video_path);
  std::shared_ptr<VideoClips> vc = std::make_shared<VideoClips>();
  Status rs = VideoClips::BuildFromVector(video_paths, 2, 1, 20, {}, 1, 480, 640, 0, 0, 14700, 2, &vc);
  EXPECT_EQ(rs, Status::OK());
  std::shared_ptr<Tensor> video;
  std::shared_ptr<Tensor> audio;
  std::map<std::string, int32_t> info;
  int32_t video_idx;
  rs = vc->GetClip(1, &video, &audio, &info, &video_idx);
  EXPECT_EQ(rs, Status::OK());
}
#endif