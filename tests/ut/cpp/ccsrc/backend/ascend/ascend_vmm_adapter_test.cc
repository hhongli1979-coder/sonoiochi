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
#include "transform/symbol/acl_rt_symbol.h"
#define private public
#define protected public
#include "plugin/device/ascend/hal/device/ascend_vmm_adapter.h"
#undef private
#undef protected

namespace mindspore {
namespace device {
namespace ascend {
class TestAscendVmmAdapter : public UT::Common {
 public:
  TestAscendVmmAdapter() = default;
  virtual ~TestAscendVmmAdapter() = default;

  void SetUp() override {
    mindspore::transform::aclrtUnmapMem_ = aclrtUnmapMem;
    mindspore::transform::aclrtReserveMemAddress_ = aclrtReserveMemAddress;
    mindspore::transform::aclrtMallocPhysical_ = aclrtMallocPhysical;
    mindspore::transform::aclrtMapMem_ = aclrtMapMem;
    mindspore::transform::aclrtFreePhysical_ = aclrtFreePhysical;
    mindspore::transform::aclrtReleaseMemAddress_ = aclrtReleaseMemAddress;
  }
  void TearDown() override {}

  AscendVmmAdapter ascend_vmm_adapter_;
};

/// Feature: test ascend vmm adapter.
/// Description: test basic allocation.
/// Expectation: can alloc memory and can not throw exception.
TEST_F(TestAscendVmmAdapter, test_basic_allocation) {
  DeviceMemPtr addr = nullptr;
  size_t size = 1024;
  size_t ret = ascend_vmm_adapter_.AllocDeviceMem(size, &addr);
  EXPECT_EQ(ret, AscendVmmAdapter::kVmmAlignSize);
}

/// Feature: test ascend vmm adapter.
/// Description: test round up.
/// Expectation: can round up.
TEST_F(TestAscendVmmAdapter, test_round_up) {
  constexpr size_t block = AscendVmmAdapter::kVmmAlignSize;
  size_t size = block + 33;
  size_t ret = ascend_vmm_adapter_.GetRoundUpAlignSize(size);
  EXPECT_EQ(ret, block * 2);
}

/// Feature: test ascend vmm adapter.
/// Description: test round down.
/// Expectation: can round down.
TEST_F(TestAscendVmmAdapter, test_round_down) {
  constexpr size_t block = AscendVmmAdapter::kVmmAlignSize;
  size_t size = block + 33;
  size_t ret = ascend_vmm_adapter_.GetRoundDownAlignSize(size);
  EXPECT_EQ(ret, block);
}

/// Feature: test ascend vmm adapter.
/// Description: test handle size.
/// Expectation: can get handle size.
TEST_F(TestAscendVmmAdapter, test_handle_size) {
  constexpr size_t block = AscendVmmAdapter::kVmmAlignSize;
  size_t size = block * 99;
  size_t ret = ascend_vmm_adapter_.GetHandleSize(size);
  EXPECT_EQ(ret, 99);
}

/// Feature: test ascend vmm adapter.
/// Description: test handle size throw.
/// Expectation: can throw exception.
TEST_F(TestAscendVmmAdapter, test_handle_size_throw) {
  constexpr size_t block = AscendVmmAdapter::kVmmAlignSize;
  size_t size = block * 99 + 233;
  EXPECT_ANY_THROW(ascend_vmm_adapter_.GetHandleSize(size));
}

/// Feature: test ascend vmm adapter.
/// Description: test find vmm segment.
/// Expectation: can not find vmm segment when not mmap memory.
TEST_F(TestAscendVmmAdapter, test_not_find_vmm_segment) {
  DeviceMemPtr addr = nullptr;
  size_t size = 1024;
  size_t ret = ascend_vmm_adapter_.AllocDeviceMem(size, &addr);
  EXPECT_EQ(ret, AscendVmmAdapter::kVmmAlignSize);
  DeviceMemPtr ret_addr = ascend_vmm_adapter_.FindVmmSegment(addr);
  EXPECT_EQ(ret_addr, nullptr);
}

/// Feature: test ascend vmm adapter.
/// Description: test find vmm segment.
/// Expectation: can find vmm segment.
TEST_F(TestAscendVmmAdapter, test_find_vmm_segment) {
  constexpr size_t size = AscendVmmAdapter::kVmmAlignSize;
  DeviceMemPtr addr = reinterpret_cast<DeviceMemPtr>(size);
  auto ret = ascend_vmm_adapter_.MmapDeviceMem(size, addr);
  EXPECT_EQ(ret, size);
  DeviceMemPtr addr2 = reinterpret_cast<DeviceMemPtr>(size * 3);
  ret = ascend_vmm_adapter_.MmapDeviceMem(size, addr2);
  EXPECT_EQ(ret, size);
  DeviceMemPtr addr3 = reinterpret_cast<DeviceMemPtr>(size + 233);
  DeviceMemPtr ret_addr = ascend_vmm_adapter_.FindVmmSegment(addr3);
  EXPECT_EQ(ret_addr, addr);
}

/// Feature: test ascend vmm adapter.
/// Description: test mmap device memory.
/// Expectation: can mmap device memory.
TEST_F(TestAscendVmmAdapter, test_mmap_device_mem_not_merge) {
  constexpr size_t size = AscendVmmAdapter::kVmmAlignSize;
  DeviceMemPtr addr = reinterpret_cast<DeviceMemPtr>(size);
  auto ret = ascend_vmm_adapter_.MmapDeviceMem(size, addr);
  EXPECT_EQ(ret, size);
  DeviceMemPtr addr2 = reinterpret_cast<DeviceMemPtr>(size * 7);
  ret = ascend_vmm_adapter_.MmapDeviceMem(size, addr2);
  EXPECT_EQ(ret, size);
  auto iter0 = ascend_vmm_adapter_.vmm_map_.find(addr);
  EXPECT_NE(iter0, ascend_vmm_adapter_.vmm_map_.end());
  auto iter1 = ascend_vmm_adapter_.vmm_map_.find(addr2);
  EXPECT_NE(iter1, ascend_vmm_adapter_.vmm_map_.end());
  EXPECT_EQ(iter0->second.size, size);
  EXPECT_EQ(iter1->second.size, size);
}

/// Feature: test ascend vmm adapter.
/// Description: test mmap device memory.
/// Expectation: can mmap device memory.
TEST_F(TestAscendVmmAdapter, test_mmap_device_merge_left) {
  constexpr size_t size = AscendVmmAdapter::kVmmAlignSize;
  DeviceMemPtr addr = reinterpret_cast<DeviceMemPtr>(size);
  auto ret = ascend_vmm_adapter_.MmapDeviceMem(size, addr);
  EXPECT_EQ(ret, size);
  DeviceMemPtr addr2 = reinterpret_cast<DeviceMemPtr>(size * 2);
  ret = ascend_vmm_adapter_.MmapDeviceMem(size, addr2);
  EXPECT_EQ(ret, size);
  DeviceMemPtr addr3 = reinterpret_cast<DeviceMemPtr>(size * 7);
  ret = ascend_vmm_adapter_.MmapDeviceMem(size, addr3);
  EXPECT_EQ(ret, size);
  auto iter0 = ascend_vmm_adapter_.vmm_map_.find(addr);
  EXPECT_NE(iter0, ascend_vmm_adapter_.vmm_map_.end());
  EXPECT_EQ(iter0->second.size, size * 2);
  auto iter1 = ascend_vmm_adapter_.vmm_map_.find(addr2);
  EXPECT_EQ(iter1, ascend_vmm_adapter_.vmm_map_.end());
  auto iter3 = ascend_vmm_adapter_.vmm_map_.find(addr3);
  EXPECT_NE(iter3, ascend_vmm_adapter_.vmm_map_.end());
  EXPECT_EQ(iter3->second.size, size);
}

/// Feature: test ascend vmm adapter.
/// Description: test mmap device memory.
/// Expectation: can mmap device memory.
TEST_F(TestAscendVmmAdapter, test_mmap_device_merge_right) {
  constexpr size_t size = AscendVmmAdapter::kVmmAlignSize;
  DeviceMemPtr addr = reinterpret_cast<DeviceMemPtr>(size * 2);
  auto ret = ascend_vmm_adapter_.MmapDeviceMem(size, addr);
  EXPECT_EQ(ret, size);
  DeviceMemPtr addr2 = reinterpret_cast<DeviceMemPtr>(size * 7);
  ret = ascend_vmm_adapter_.MmapDeviceMem(size, addr2);
  EXPECT_EQ(ret, size);
  DeviceMemPtr addr3 = reinterpret_cast<DeviceMemPtr>(size);
  ret = ascend_vmm_adapter_.MmapDeviceMem(size, addr3);
  EXPECT_EQ(ret, size);

  auto iter0 = ascend_vmm_adapter_.vmm_map_.find(addr);
  EXPECT_EQ(iter0, ascend_vmm_adapter_.vmm_map_.end());
  auto iter1 = ascend_vmm_adapter_.vmm_map_.find(addr2);
  EXPECT_NE(iter1, ascend_vmm_adapter_.vmm_map_.end());
  EXPECT_EQ(iter1->second.size, size);
  auto iter3 = ascend_vmm_adapter_.vmm_map_.find(addr3);
  EXPECT_NE(iter3, ascend_vmm_adapter_.vmm_map_.end());
  EXPECT_EQ(iter3->second.size, size * 2);
}

/// Feature: test ascend vmm adapter.
/// Description: test mmap device memory.
/// Expectation: can mmap device memory.
TEST_F(TestAscendVmmAdapter, test_mmap_device_merge) {
  constexpr size_t size = AscendVmmAdapter::kVmmAlignSize;
  DeviceMemPtr addr = reinterpret_cast<DeviceMemPtr>(size);
  auto ret = ascend_vmm_adapter_.MmapDeviceMem(size, addr);
  EXPECT_EQ(ret, size);
  DeviceMemPtr addr2 = reinterpret_cast<DeviceMemPtr>(size * 3);
  ret = ascend_vmm_adapter_.MmapDeviceMem(size, addr2);
  EXPECT_EQ(ret, size);
  DeviceMemPtr addr3 = reinterpret_cast<DeviceMemPtr>(size * 2);
  ret = ascend_vmm_adapter_.MmapDeviceMem(size, addr3);
  EXPECT_EQ(ret, size);

  auto iter0 = ascend_vmm_adapter_.vmm_map_.find(addr);
  EXPECT_NE(iter0, ascend_vmm_adapter_.vmm_map_.end());
  EXPECT_EQ(iter0->second.size, size * 3);
  auto iter1 = ascend_vmm_adapter_.vmm_map_.find(addr2);
  EXPECT_EQ(iter1, ascend_vmm_adapter_.vmm_map_.end());
  auto iter3 = ascend_vmm_adapter_.vmm_map_.find(addr3);
  EXPECT_EQ(iter3, ascend_vmm_adapter_.vmm_map_.end());
}

/// Feature: test ascend vmm adapter.
/// Description: test mmap device memory.
/// Expectation: can mmap device memory.
TEST_F(TestAscendVmmAdapter, test_mmap_device_merge2) {
  constexpr size_t size = AscendVmmAdapter::kVmmAlignSize;
  DeviceMemPtr addr = reinterpret_cast<DeviceMemPtr>(size);
  auto ret = ascend_vmm_adapter_.MmapDeviceMem(size, addr);
  EXPECT_EQ(ret, size);
  DeviceMemPtr addr2 = reinterpret_cast<DeviceMemPtr>(size * 7);
  ret = ascend_vmm_adapter_.MmapDeviceMem(size, addr2);
  EXPECT_EQ(ret, size);
  DeviceMemPtr addr3 = reinterpret_cast<DeviceMemPtr>(size * 2);
  ret = ascend_vmm_adapter_.MmapDeviceMem(size * 5, addr3);
  EXPECT_EQ(ret, size * 5);

  auto iter0 = ascend_vmm_adapter_.vmm_map_.find(addr);
  EXPECT_NE(iter0, ascend_vmm_adapter_.vmm_map_.end());
  EXPECT_EQ(iter0->second.size, size * 7);
  auto iter1 = ascend_vmm_adapter_.vmm_map_.find(addr2);
  EXPECT_EQ(iter1, ascend_vmm_adapter_.vmm_map_.end());
  auto iter3 = ascend_vmm_adapter_.vmm_map_.find(addr3);
  EXPECT_EQ(iter3, ascend_vmm_adapter_.vmm_map_.end());
}

/// Feature: test ascend vmm adapter.
/// Description: test mmap device memory.
/// Expectation: can mmap device memory.
TEST_F(TestAscendVmmAdapter, test_mmap_device_merge_err) {
  constexpr size_t size = AscendVmmAdapter::kVmmAlignSize;
  DeviceMemPtr addr = reinterpret_cast<DeviceMemPtr>(size);
  auto ret = ascend_vmm_adapter_.MmapDeviceMem(size * 3, addr);
  EXPECT_EQ(ret, size * 3);
  DeviceMemPtr addr2 = reinterpret_cast<DeviceMemPtr>(size * 2);
  ret = ascend_vmm_adapter_.MmapDeviceMem(size, addr2);
  EXPECT_EQ(ret, 0);
}

/// Feature: test ascend vmm adapter.
/// Description: test mmap device memory.
/// Expectation: can mmap device memory.
TEST_F(TestAscendVmmAdapter, test_mmap_device_merge_err2) {
  constexpr size_t size = AscendVmmAdapter::kVmmAlignSize;
  DeviceMemPtr addr = reinterpret_cast<DeviceMemPtr>(size * 2);
  auto ret = ascend_vmm_adapter_.MmapDeviceMem(size * 3, addr);
  EXPECT_EQ(ret, size * 3);
  DeviceMemPtr addr2 = reinterpret_cast<DeviceMemPtr>(size);
  ret = ascend_vmm_adapter_.MmapDeviceMem(size * 2, addr2);
  EXPECT_EQ(ret, 0);
}

/// Feature: test ascend vmm adapter.
/// Description: test eager free memory.
/// Expectation: can eager free memory.
TEST_F(TestAscendVmmAdapter, test_eager_free_0) {
  constexpr size_t size = AscendVmmAdapter::kVmmAlignSize;
  DeviceMemPtr addr = reinterpret_cast<DeviceMemPtr>(size);
  auto ret = ascend_vmm_adapter_.MmapDeviceMem(size * 7, addr);
  EXPECT_EQ(ret, size * 7);
  size_t ret_size = ascend_vmm_adapter_.EagerFreeDeviceMem(addr, size * 3);
  EXPECT_EQ(ret_size, size * 3);

  EXPECT_EQ(ascend_vmm_adapter_.vmm_map_.size(), 1);
  auto iter0 = ascend_vmm_adapter_.vmm_map_.find(addr);
  EXPECT_EQ(iter0, ascend_vmm_adapter_.vmm_map_.end());
  auto iter1 = ascend_vmm_adapter_.vmm_map_.find(reinterpret_cast<DeviceMemPtr>(size * 4));
  EXPECT_NE(iter1, ascend_vmm_adapter_.vmm_map_.end());
  EXPECT_EQ(iter1->second.size, size * 4);
}

/// Feature: test ascend vmm adapter.
/// Description: test eager free memory.
/// Expectation: can eager free memory.
TEST_F(TestAscendVmmAdapter, test_eager_free_1) {
  constexpr size_t size = AscendVmmAdapter::kVmmAlignSize;
  DeviceMemPtr addr = reinterpret_cast<DeviceMemPtr>(size);
  auto ret = ascend_vmm_adapter_.MmapDeviceMem(size * 7, addr);
  EXPECT_EQ(ret, size * 7);
  DeviceMemPtr addr2 = reinterpret_cast<DeviceMemPtr>(size * 7);
  size_t ret_size = ascend_vmm_adapter_.EagerFreeDeviceMem(addr2, size);
  EXPECT_EQ(ret_size, size);

  EXPECT_EQ(ascend_vmm_adapter_.vmm_map_.size(), 1);
  auto iter0 = ascend_vmm_adapter_.vmm_map_.find(addr);
  EXPECT_NE(iter0, ascend_vmm_adapter_.vmm_map_.end());
  EXPECT_EQ(iter0->second.size, size * 6);
}

/// Feature: test ascend vmm adapter.
/// Description: test eager free memory.
/// Expectation: can eager free memory.
TEST_F(TestAscendVmmAdapter, test_eager_free_2) {
  constexpr size_t size = AscendVmmAdapter::kVmmAlignSize;
  DeviceMemPtr addr = reinterpret_cast<DeviceMemPtr>(size);
  auto ret = ascend_vmm_adapter_.MmapDeviceMem(size * 7, addr);
  EXPECT_EQ(ret, size * 7);
  DeviceMemPtr addr2 = reinterpret_cast<DeviceMemPtr>(size * 2);
  size_t ret_size = ascend_vmm_adapter_.EagerFreeDeviceMem(addr2, size);
  EXPECT_EQ(ret_size, size);

  EXPECT_EQ(ascend_vmm_adapter_.vmm_map_.size(), 2);
  auto iter0 = ascend_vmm_adapter_.vmm_map_.find(addr);
  EXPECT_NE(iter0, ascend_vmm_adapter_.vmm_map_.end());
  EXPECT_EQ(iter0->second.size, size);
  auto iter1 = ascend_vmm_adapter_.vmm_map_.find(reinterpret_cast<DeviceMemPtr>(size * 3));
  EXPECT_NE(iter1, ascend_vmm_adapter_.vmm_map_.end());
  EXPECT_EQ(iter1->second.size, size * 5);
}
}  // namespace ascend
}  // namespace device
}  // namespace mindspore