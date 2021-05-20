/**
 * Copyright 2020 Huawei Technologies Co., Ltd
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

#include <memory>
#include <string>

#include "common/common_test.h"
#include "ps/core/cluster_config.h"

namespace mindspore {
namespace ps {
namespace core {
class TestClusterConfig : public UT::Common {
 public:
  TestClusterConfig() = default;
  virtual ~TestClusterConfig() = default;
  void SetUp() override {}
  void TearDown() override {}
};

TEST_F(TestClusterConfig, HeartbeatInterval) {
  PSContext::instance()->cluster_config().Init(2, 2, "127.0.0.1", 8080);
  EXPECT_TRUE(PSContext::instance()->cluster_config().heartbeat_interval_ == 3);
  PSContext::instance()->cluster_config().heartbeat_interval_ = 100;
  EXPECT_TRUE(PSContext::instance()->cluster_config().heartbeat_interval_ == 100);
  EXPECT_STREQ(PSContext::instance()->cluster_config().scheduler_host_.c_str(), "127.0.0.1");
  EXPECT_TRUE(PSContext::instance()->cluster_config().scheduler_port_ == 8080);
}
}  // namespace core
}  // namespace ps
}  // namespace mindspore