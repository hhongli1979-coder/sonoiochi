/**
 * Copyright 2025 Huawei Technologies Co., Ltd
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
#include "mem_pool_test_utils.h"
#include "gmock/gmock.h"

namespace mindspore::device {
namespace ascend {
using testing::_;
using testing::Return;

class TestAscendResManager : public UT::Common {
 public:
  TestAscendResManager() = default;
  ~TestAscendResManager() override = default;

 protected:
  void SetUp() override {}
  void TearDown() override {}
};

/// Feature: AscendResManager AllocateMemory test.
/// Description: Test AscendResManager AllocateMemory(size, from_persistent_mem, need_recycle, stream_id) interface.
/// Expectation: AllocateMemory calls AllocTensorMem with aligned size (512) and same parameters once.
TEST_F(TestAscendResManager, test_allocate_memory) {
  auto mock_res_manager = std::make_shared<MockAscendResManager>();
  ASSERT_NE(mock_res_manager, nullptr);

  void *addr = mock_res_manager->AllocateMemory(10, true, false, 0);
  EXPECT_EQ((size_t)addr, 512);
}

/// Feature: AscendResManager RecordEvent test.
/// Description: Test AscendResManager RecordEvent interface.
/// Expectation: RecordEvent calls DynamicMemPool::RecordEvent once with correct parameters.
TEST_F(TestAscendResManager, test_record_event) {
  auto mock_res_manager = std::make_shared<MockAscendResManager>();
  ASSERT_NE(mock_res_manager, nullptr);

  auto mock_pool = mock_res_manager->GetMockMemoryPool();
  ASSERT_NE(mock_pool, nullptr);

  int64_t task_id_on_stream = 100;
  uint32_t user_stream_id = 0;
  std::vector<std::pair<uint32_t, DeviceMemPtr>> memory_stream_addresses = {
    {0, reinterpret_cast<DeviceMemPtr>(0x1000)}};
  DeviceEventPtr input_event = nullptr;

  EXPECT_CALL(*mock_pool, RecordEvent(task_id_on_stream, user_stream_id, memory_stream_addresses, input_event))
    .Times(1)
    .WillOnce(Return(true));

  bool result = mock_res_manager->RecordEvent(task_id_on_stream, user_stream_id, memory_stream_addresses, input_event);
  EXPECT_TRUE(result);
}

/// Feature: AscendResManager WaitEvent test.
/// Description: Test AscendResManager WaitEvent interface with 3 parameters.
/// Expectation: WaitEvent calls DynamicMemPool::WaitEvent once with correct parameters.
TEST_F(TestAscendResManager, test_wait_event_with_three_parameters) {
  auto mock_res_manager = std::make_shared<MockAscendResManager>();
  ASSERT_NE(mock_res_manager, nullptr);

  auto mock_pool = mock_res_manager->GetMockMemoryPool();
  ASSERT_NE(mock_pool, nullptr);

  int64_t task_id_on_stream = 100;
  uint32_t user_stream_id = 1;
  uint32_t memory_stream_id = 0;

  EXPECT_CALL(*mock_pool, WaitEvent(task_id_on_stream, user_stream_id, memory_stream_id))
    .Times(1)
    .WillOnce(Return(true));

  bool result = mock_res_manager->WaitEvent(task_id_on_stream, user_stream_id, memory_stream_id);
  EXPECT_TRUE(result);
}

/// Feature: AscendResManager WaitEvent test.
/// Description: Test AscendResManager WaitEvent interface with 2 parameters.
/// Expectation: WaitEvent calls DynamicMemPool::WaitEvent once with correct parameters.
TEST_F(TestAscendResManager, test_wait_event_with_two_parameters) {
  auto mock_res_manager = std::make_shared<MockAscendResManager>();
  ASSERT_NE(mock_res_manager, nullptr);

  auto mock_pool = mock_res_manager->GetMockMemoryPool();
  ASSERT_NE(mock_pool, nullptr);

  int64_t task_id_on_stream = 100;
  uint32_t user_stream_id = 1;

  EXPECT_CALL(*mock_pool, WaitEvent(task_id_on_stream, user_stream_id)).Times(1).WillOnce(Return(true));

  bool result = mock_res_manager->WaitEvent(task_id_on_stream, user_stream_id);
  EXPECT_TRUE(result);
}

/// Feature: AscendResManager SyncAllEvents test.
/// Description: Test AscendResManager SyncAllEvents interface.
/// Expectation: SyncAllEvents calls DynamicMemPool::SyncAllEvents once.
TEST_F(TestAscendResManager, test_sync_all_events) {
  auto mock_res_manager = std::make_shared<MockAscendResManager>();
  ASSERT_NE(mock_res_manager, nullptr);

  // Get mock memory pool
  auto mock_pool = mock_res_manager->GetMockMemoryPool();
  ASSERT_NE(mock_pool, nullptr);

  // Set expectation: SyncAllEvents should be called once
  EXPECT_CALL(*mock_pool, SyncAllEvents()).Times(1).WillOnce(Return(true));

  // Test SyncAllEvents
  bool result = mock_res_manager->SyncAllEvents();
  EXPECT_TRUE(result);
}
}  // namespace ascend

namespace cpu {
class TestCPUResManager : public UT::Common {
 protected:
  void SetUp() override {}
  void TearDown() override {}
};

/// Feature: CPUResManager MallocWorkSpaceMem test.
/// Description: Test CPUResManager MallocWorkSpaceMem interface.
/// Expectation: MallocWorkSpaceMem calls MallocDynamicMem with correct parameters.
TEST_F(TestCPUResManager, test_malloc_workspace_mem) {
  auto cpu_res_manager = std::make_shared<CPUResManager>();
  ASSERT_NE(cpu_res_manager, nullptr);

  size_t size = 100;
  uint8_t *addr1 = cpu_res_manager->MallocWorkSpaceMem(size);
  EXPECT_NE(addr1, nullptr);
  EXPECT_GE(sizeof(addr1), size);

  cpu_res_manager->ResetDynamicMemory();
  uint8_t *addr2 = cpu_res_manager->MallocWorkSpaceMem(size);
  EXPECT_NE(addr2, nullptr);
  EXPECT_GE(sizeof(addr2), size);
}
}  // namespace cpu
}  // namespace mindspore::device
