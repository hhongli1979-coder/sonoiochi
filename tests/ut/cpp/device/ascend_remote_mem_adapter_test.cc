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

#include <cstdlib>
#include <memory>
#include "common/common_test.h"
#include "plugin/res_manager/ascend/symbol_interface/acl_uvm_symbol.h"
#include "plugin/res_manager/ascend/mem_manager/ascend_remote_mem_adapter.h"

namespace mindspore {
namespace device {
namespace ascend {
class TestAscendRemoteMemAdapter : public UT::Common {
 protected:
  void SetUp() override {
    mindspore::device::ascend::halCreateDom_ = halCreateDom;
    mindspore::device::ascend::halDestroyDom_ = halDestroyDom;
    mindspore::device::ascend::halDomAddProc_ = halDomAddProc;
    mindspore::device::ascend::halDomDelProc_ = halDomDelProc;
    mindspore::device::ascend::halUvmAllocManaged_ = halUvmAllocManaged;
    mindspore::device::ascend::halUvmFreeManaged_ = halUvmFreeManaged;
    mindspore::device::ascend::halUvmMemAdvise_ = halUvmMemAdvise;
    mindspore::device::ascend::halUvmMemQuery_ = halUvmMemQuery;
    mindspore::device::ascend::halUvmPrefetch_ = halUvmPrefetch;
    mindspore::device::ascend::halUvmPrefetchAsync_ = halUvmPrefetchAsync;
    mindspore::device::ascend::halUvmIsPrefetching_ = halUvmIsPrefetching;
    mindspore::device::ascend::halUvmFreePhyMem_ = halUvmFreePhyMem;
    mindspore::device::ascend::halUvmWaitPrefetchFinished_ = halUvmWaitPrefetchFinished;
    mindspore::device::ascend::halUvmMemcpy_ = halUvmMemcpy;
    mindspore::device::ascend::halUvmMemcpyAsync_ = halUvmMemcpyAsync;
    mindspore::device::ascend::halUvmWaitMemcpyAsyncFinished_ = halUvmWaitMemcpyAsyncFinished;
    mindspore::device::ascend::halUvmFreePhyMemAsync_ = halUvmFreePhyMemAsync;
    mindspore::device::ascend::halUvmMemset_ = halUvmMemset;
    mindspore::device::ascend::halUvmMemsetManagedAsync_ = halUvmMemsetManagedAsync;
  }
  void TearDown() override {}
};

/// Feature: AscendRemoteMemAdapter
/// Description: Test GetRoundUpAlignSize method
/// Expectation: Return correctly aligned size
TEST_F(TestAscendRemoteMemAdapter, test_get_round_up_align_size) {
  auto &adapter = AscendRemoteMemAdapter::GetInstance();

  // Test with size 0
  EXPECT_EQ(adapter.GetRoundUpAlignSize(0), 2 * 1024 * 1024);

  // Test with size less than alignment
  EXPECT_EQ(adapter.GetRoundUpAlignSize(1), 2 * 1024 * 1024);
  EXPECT_EQ(adapter.GetRoundUpAlignSize(1024), 2 * 1024 * 1024);
  EXPECT_EQ(adapter.GetRoundUpAlignSize(1024 * 1024), 2 * 1024 * 1024);

  // Test with size equal to alignment
  EXPECT_EQ(adapter.GetRoundUpAlignSize(2 * 1024 * 1024), 2 * 1024 * 1024);

  // Test with size greater than alignment
  EXPECT_EQ(adapter.GetRoundUpAlignSize(2 * 1024 * 1024 + 1), 4 * 1024 * 1024);
  EXPECT_EQ(adapter.GetRoundUpAlignSize(3 * 1024 * 1024), 4 * 1024 * 1024);
}

/// Feature: AscendRemoteMemAdapter
/// Description: Test GetRoundDownAlignSize method
/// Expectation: Return correctly aligned size
TEST_F(TestAscendRemoteMemAdapter, test_get_round_down_align_size) {
  auto &adapter = AscendRemoteMemAdapter::GetInstance();

  // Test with size 0
  EXPECT_EQ(adapter.GetRoundDownAlignSize(0), 0);

  // Test with size less than alignment
  EXPECT_EQ(adapter.GetRoundDownAlignSize(1), 0);
  EXPECT_EQ(adapter.GetRoundDownAlignSize(1024), 0);
  EXPECT_EQ(adapter.GetRoundDownAlignSize(1024 * 1024), 0);

  // Test with size equal to alignment
  EXPECT_EQ(adapter.GetRoundDownAlignSize(2 * 1024 * 1024), 2 * 1024 * 1024);

  // Test with size greater than alignment
  EXPECT_EQ(adapter.GetRoundDownAlignSize(2 * 1024 * 1024 + 1), 2 * 1024 * 1024);
  EXPECT_EQ(adapter.GetRoundDownAlignSize(3 * 1024 * 1024), 2 * 1024 * 1024);
  EXPECT_EQ(adapter.GetRoundDownAlignSize(4 * 1024 * 1024), 4 * 1024 * 1024);
}

/// Feature: AscendRemoteMemAdapter
/// Description: Test AllocUnifiedMem and FreeUnifiedMem methods
/// Expectation: Return valid pointer for allocation and true for deallocation
TEST_F(TestAscendRemoteMemAdapter, test_alloc_free_unified_mem) {
  auto &adapter = AscendRemoteMemAdapter::GetInstance();

  // Skip test if remote memory is not enabled
  if (!AscendRemoteMemAdapter::IsEnabled()) {
    GTEST_SKIP() << "Remote memory is not enabled, skipping allocation test";
  }

  // Test allocation with size 0
  void *ptr1 = adapter.AllocUnifiedMem(0);
  EXPECT_NE(ptr1, nullptr);
  EXPECT_TRUE(adapter.FreeUnifiedMem(ptr1));

  // Test allocation with small size
  void *ptr2 = adapter.AllocUnifiedMem(1024);
  EXPECT_NE(ptr2, nullptr);
  EXPECT_TRUE(adapter.FreeUnifiedMem(ptr2));

  // Test allocation with large size
  void *ptr3 = adapter.AllocUnifiedMem(10 * 1024 * 1024);
  EXPECT_NE(ptr3, nullptr);
  EXPECT_TRUE(adapter.FreeUnifiedMem(ptr3));
}

/// Feature: AscendRemoteMemAdapter
/// Description: Test SetUvmAdvise method
/// Expectation: Return true for valid parameters
TEST_F(TestAscendRemoteMemAdapter, test_set_uvm_advise) {
  auto &adapter = AscendRemoteMemAdapter::GetInstance();

  // Skip test if remote memory is not enabled
  if (!AscendRemoteMemAdapter::IsEnabled()) {
    GTEST_SKIP() << "Remote memory is not enabled, skipping UVM advise test";
  }

  // Test with valid parameters
  void *ptr = adapter.AllocUnifiedMem(1024);
  ASSERT_NE(ptr, nullptr);

  // Test setting UVM advise for remote memory
  EXPECT_TRUE(adapter.SetUvmAdvise(ptr, 1024, true));

  // Test setting UVM advise for host memory
  EXPECT_TRUE(adapter.SetUvmAdvise(ptr, 1024, false));

  // Clean up
  EXPECT_TRUE(adapter.FreeUnifiedMem(ptr));
}

/// Feature: AscendRemoteMemAdapter
/// Description: Test edge cases and error handling
/// Expectation: Handle edge cases gracefully
TEST_F(TestAscendRemoteMemAdapter, test_edge_cases) {
  auto &adapter = AscendRemoteMemAdapter::GetInstance();

  // Skip test if remote memory is not enabled
  if (!AscendRemoteMemAdapter::IsEnabled()) {
    GTEST_SKIP() << "Remote memory is not enabled, skipping edge cases test";
  }

  // Test FreeUnifiedMem with nullptr
  EXPECT_FALSE(adapter.FreeUnifiedMem(nullptr));

  // Test SetUvmAdvise with nullptr
  EXPECT_FALSE(adapter.SetUvmAdvise(nullptr, 1024, true));

  // Test SetUvmAdvise with zero size
  void *ptr = adapter.AllocUnifiedMem(1024);
  ASSERT_NE(ptr, nullptr);
  EXPECT_TRUE(adapter.SetUvmAdvise(ptr, 0, true));
  EXPECT_TRUE(adapter.FreeUnifiedMem(ptr));
}

/// Feature: AscendRemoteMemAdapter
/// Description: Test singleton pattern
/// Expectation: Return same instance for multiple GetInstance calls
TEST_F(TestAscendRemoteMemAdapter, test_singleton_pattern) {
  auto &instance1 = AscendRemoteMemAdapter::GetInstance();
  auto &instance2 = AscendRemoteMemAdapter::GetInstance();

  // Both references should point to the same instance
  EXPECT_EQ(&instance1, &instance2);
}

}  // namespace ascend
}  // namespace device
}  // namespace mindspore