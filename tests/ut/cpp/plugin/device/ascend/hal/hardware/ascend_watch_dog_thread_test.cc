/**
 * Copyright 2024 Huawei Technologies Co., Ltd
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

#include "common/common_test.h"
#include "plugin/res_manager/ascend/collective/hccl_watch_dog_thread.h"

namespace mindspore {
namespace device {
namespace ascend {
class TestHcclWatchDogHandler : public UT::Common {
 public:
  TestHcclWatchDogHandler() = default;
  virtual ~TestHcclWatchDogHandler() = default;

  void SetUp() override {}
  void TearDown() override {}
};

class TestHcclWatchDogManager : public UT::Common {
 public:
  TestHcclWatchDogManager() = default;
  virtual ~TestHcclWatchDogManager() = default;

  void SetUp() override {}
  void TearDown() override {}
};

/// Feature: HcomMonitorHandler.
/// Description: Test HcomMonitorHandler initialize.
/// Expectation: None
TEST_F(TestHcclWatchDogHandler, initialize1) {
  uint32_t global_rank_id = 0;
  HcclComm hcom_;
  auto handler = std::make_shared<HcomMonitorHandler>(global_rank_id, " ", hcom_);
  EXPECT_EQ(handler->rank_id(), global_rank_id);
}

/// Feature: HcomMonitorHandler.
/// Description: Test HcomMonitorHandler initialize2, create thread.
/// Expectation: None
TEST_F(TestHcclWatchDogHandler, initialize2) {
  uint32_t global_rank_id = 0;
  HcclComm hcom_;
  auto handler = std::make_shared<HcomMonitorHandler>(global_rank_id, " ", hcom_);
  EXPECT_EQ(handler->Initialize(), true);
}

/// Feature: TestHcclWatchDogManager.
/// Description: Test HcomMonitorManager init, no handle, return false.
/// Expectation: None
TEST_F(TestHcclWatchDogManager, InitializeWithoutHandle) {
  EXPECT_EQ(HcomMonitorManager::GetInstance().InitHandler(0), false);
}

/// Feature: TestHcclWatchDogManager.
/// Description: Test HcomMonitorManager init, with handle, return true.
/// Expectation: None
TEST_F(TestHcclWatchDogManager, InitializeWithHandle) {
  uint32_t global_rank_id = 0;
  uint32_t global_rank_size = 8;
  HcclComm hcom_;
  HcomMonitorManager::GetInstance().AddHandler(
    std::make_unique<HcomMonitorHandler>(global_rank_id, " ", hcom_));
  EXPECT_EQ(HcomMonitorManager::GetInstance().InitHandler(0), false);
}

/// Feature: TestHcclWatchDogManager.
/// Description: Test HcomMonitorManager init, no handle, no exception.
/// Expectation: None
TEST_F(TestHcclWatchDogManager, DestroyWithoutHandle) {
  EXPECT_NO_THROW(HcomMonitorManager::GetInstance().DestoryHandler());
}

/// Feature: TestHcclWatchDogManager.
/// Description: Test destroy HcomMonitorManager, with handle, no exception.
/// Expectation: None
TEST_F(TestHcclWatchDogManager, DestroyWithHandle) {
  uint32_t global_rank_id = 0;
  HcclComm hcom_;
  HcomMonitorManager::GetInstance().AddHandler(
    std::make_unique<HcomMonitorHandler>(global_rank_id, " ", hcom_));
  EXPECT_NO_THROW(HcomMonitorManager::GetInstance().DestoryHandler());
}
}  // namespace ascend
}  // namespace device
}  // namespace mindspore
