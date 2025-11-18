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

#include <memory>
#include "common/common_test.h"
#include "plugin/res_manager/ascend/symbol_interface/acl_uvm_symbol.h"
#include "plugin/res_manager/ascend/symbol_interface/acl_rt_symbol.h"
#include "plugin/res_manager/ascend/symbol_interface/acl_symbol.h"
#include "plugin/res_manager/ascend/symbol_interface/symbol_utils.h"
#include "plugin/res_manager/ascend/mem_manager/ascend_remote_mem_adapter.h"
#include "uvm_dom_mng.h"
#include "acl/acl_rt.h"


#define CHECK_ACL(func, ...)                                                          \
  do {                                                                                \
    aclError ret = CALL_ASCEND_API(func, ##__VA_ARGS__);                              \
    if (ret != ACL_SUCCESS) {                                                         \
      MS_LOG(ERROR) << "Call " <<  #func << " failed, ret[" << ret << "]";            \
    }                                                                                 \
  } while (0);

namespace mindspore {
namespace device {
namespace ascend {



class AscendUvmInterfaceTest : public UT::Common {
 protected:
  void SetUp() override {
    // Load Aclapi.
    static std::string ascend_path = "/data1/dingjinshan/Ascend/hdk_cann/ascend-toolkit/latest/aarch64-linux/";
    mindspore::device::ascend::LoadAclApiSymbol(ascend_path);
    mindspore::device::ascend::LoadAclRtApiSymbol(ascend_path);
    mindspore::device::ascend::LoadAclUvmApiSymbol();
    CHECK_ACL(aclInit, nullptr);
    CHECK_ACL(aclrtSetDevice, device_id_);
    CHECK_ACL(aclrtCreateContext, &context_, device_id_);
    CHECK_ACL(aclrtCreateStream, &stream_);
    // Delete domain if exist.
    (void)DelProcAndDestroyDom(dom_name_, device_id_);
    CHECK_ACL(halCreateDom, dom_name_.data(), 0);
    CHECK_ACL(halDomAddProc, dom_name_.data(), device_id_);
    // Initialize memory adapter for testing
    mem_adapter_ = &AscendRemoteMemAdapter::GetInstance();
  }

  void TearDown() override {
    // Clean up allocated memory
    if (test_memory_ != nullptr) {
      mem_adapter_->FreeUnifiedMem(test_memory_);
      test_memory_ = nullptr;
    }
    CHECK_ACL(halDomDelProc, dom_name_.data(), device_id_);
    CHECK_ACL(halDestroyDom, dom_name_.data(), 0);
    CHECK_ACL(aclrtDestroyStream, stream_);
    CHECK_ACL(aclrtDestroyContext, context_);
    CHECK_ACL(aclrtResetDevice, device_id_);
    CHECK_ACL(aclFinalize);
  }
 private:
  void DelProcAndDestroyDom(const std::string dom_name, uint32_t device_id) {
    auto del_proc = CALL_ASCEND_API(halDomDelProc, dom_name.data(), device_id);
    if (del_proc != ACL_SUCCESS) {
      MS_LOG(INFO) << "Failed to call halDomDelProc, ret: " << del_proc;
    }
    MS_LOG(INFO) << "Delete pid '" << getpid() << "' from domain[" << dom_name << "].";
    auto destroy_dom_ret = CALL_ASCEND_API(halDestroyDom, dom_name.data(), 0);
    if (destroy_dom_ret != ACL_SUCCESS) {
      MS_LOG(INFO) << "Failed to call halDestroyDom, ret: " << destroy_dom_ret;
    }
  }

  uint32_t device_id_ = 0;
  std::string dom_name_ = "test_dom";
  aclrtContext context_ = nullptr;
  aclrtStream stream_ = nullptr;
  AscendRemoteMemAdapter* mem_adapter_ = nullptr;
  void* test_memory_ = nullptr;
  const size_t test_memory_size_ = 1024 * 1024; // 1MB for testing
};

// Test singleton instance
TEST_F(AscendUvmInterfaceTest, TestSingleton) {
  auto& instance1 = AscendUvmInterface::GetInstance();
  auto& instance2 = AscendUvmInterface::GetInstance();
  ASSERT_EQ(&instance1, &instance2);
}

// Test HasDeviceMem with valid pointer and valid device ID
TEST_F(AscendUvmInterfaceTest, TestHasDeviceMem) {
  AscendUvmInterface& interface = AscendUvmInterface::GetInstance();
  // Allocate memory using AscendRemoteMemAdapter
  test_memory_ = mem_adapter_->AllocUnifiedMem(test_memory_size_);
  ASSERT_NE(test_memory_, nullptr);
  EXPECT_FALSE(interface.HasDeviceMem(0, test_memory_));
  //Set uvm advise to remote or device.
  (void)mem_adapter_->SetUvmAdvise(test_memory_, test_memory_size_, true);
  EXPECT_FALSE(interface.HasDeviceMem(0, test_memory_));
  EXPECT_TRUE(interface.HasDeviceMem(UVM_HOST_ID, test_memory_));
  (void)mem_adapter_->SetUvmAdvise(test_memory_, test_memory_size_, true);
  EXPECT_TRUE(interface.HasDeviceMem(0, test_memory_));
  // Free the allocated memory
  mem_adapter_->FreeUnifiedMem(test_memory_);
  test_memory_ = nullptr;
}

// Test IsUpdating
TEST_F(AscendUvmInterfaceTest, TestIsUpdating) {
  AscendUvmInterface& interface = AscendUvmInterface::GetInstance();
  // Allocate memory using AscendRemoteMemAdapter
  test_memory_ = mem_adapter_->AllocUnifiedMem(test_memory_size_);
  ASSERT_NE(test_memory_, nullptr) << "Failed to allocate unified memory";

  EXPECT_FALSE(interface.IsUpdating(0, test_memory_, test_memory_size_));
  // Free the allocated memory
  mem_adapter_->FreeUnifiedMem(test_memory_);
  test_memory_ = nullptr;
}

// Test DetachDevice with valid parameters
TEST_F(AscendUvmInterfaceTest, TestDetachDeviceValidParams) {
  AscendUvmInterface& interface = AscendUvmInterface::GetInstance();
  // Allocate memory using AscendRemoteMemAdapter
  test_memory_ = mem_adapter_->AllocUnifiedMem(test_memory_size_);
  ASSERT_NE(test_memory_, nullptr) << "Failed to allocate unified memory";

  void* stream_ptr = stream_;
  EXPECT_FALSE(interface.DetachDevice(0, test_memory_, test_memory_size_, true, stream_ptr));
  // Free the allocated memory
  mem_adapter_->FreeUnifiedMem(test_memory_);
  test_memory_ = nullptr;
}
// Test edge cases for HasDeviceMem
TEST_F(AscendUvmInterfaceTest, TestHasDeviceMemEdgeCases) {
  AscendUvmInterface& interface = AscendUvmInterface::GetInstance();

  // Test with null pointer
  void* null_ptr = nullptr;
  EXPECT_FALSE(interface.HasDeviceMem(0, null_ptr));

  // Allocate memory using AscendRemoteMemAdapter
  test_memory_ = mem_adapter_->AllocUnifiedMem(test_memory_size_);
  ASSERT_NE(test_memory_, nullptr) << "Failed to allocate unified memory";

  EXPECT_TRUE(interface.HasDeviceMem(0, test_memory_));

  // Test with different device IDs
  EXPECT_TRUE(interface.HasDeviceMem(1, test_memory_));
  EXPECT_TRUE(interface.HasDeviceMem(7, test_memory_));
  EXPECT_TRUE(interface.HasDeviceMem(15, test_memory_));
  // Free the allocated memory
  mem_adapter_->FreeUnifiedMem(test_memory_);
  test_memory_ = nullptr;
}

// Test UpdateDeviceToRemote
TEST_F(AscendUvmInterfaceTest, TestUpdateDeviceToRemote) {
  AscendUvmInterface& interface = AscendUvmInterface::GetInstance();
  // Allocate memory using AscendRemoteMemAdapter
  test_memory_ = mem_adapter_->AllocUnifiedMem(test_memory_size_);
  ASSERT_NE(test_memory_, nullptr) << "Failed to allocate unified memory";

  void* stream_ptr = reinterpret_cast<void*>(0x12345678);
  EXPECT_TRUE(interface.UpdateDeviceToRemote(0, test_memory_, test_memory_size_, stream_ptr));
  // Free the allocated memory
  mem_adapter_->FreeUnifiedMem(test_memory_);
  test_memory_ = nullptr;
}

// Test UpdateRemoteToDevice
TEST_F(AscendUvmInterfaceTest, TestUpdateRemoteToDevice) {
  AscendUvmInterface& interface = AscendUvmInterface::GetInstance();
  // Allocate memory using AscendRemoteMemAdapter
  test_memory_ = mem_adapter_->AllocUnifiedMem(test_memory_size_);
  ASSERT_NE(test_memory_, nullptr) << "Failed to allocate unified memory";

  void* stream_ptr = reinterpret_cast<void*>(0x12345678);
  EXPECT_TRUE(interface.UpdateRemoteToDevice(0, test_memory_, test_memory_size_, stream_ptr));
  // Free the allocated memory
  mem_adapter_->FreeUnifiedMem(test_memory_);
  test_memory_ = nullptr;
}

// Test CopyHostToRemote
TEST_F(AscendUvmInterfaceTest, TestCopyHostToRemote) {
  AscendUvmInterface& interface = AscendUvmInterface::GetInstance();
  // Allocate memory using CPU malloc for source
  int src_data = 42;

  // Allocate memory using AscendRemoteMemAdapter for destination
  test_memory_ = mem_adapter_->AllocUnifiedMem(test_memory_size_);
  ASSERT_NE(test_memory_, nullptr) << "Failed to allocate unified memory for destination";

  void* stream_ptr = reinterpret_cast<void*>(0x12345678);
  EXPECT_TRUE(interface.CopyHostToRemote(&src_data, test_memory_, sizeof(src_data), stream_ptr));
  // Free the allocated memory
  mem_adapter_->FreeUnifiedMem(test_memory_);
  test_memory_ = nullptr;
}

// Test CopyRemoteToHost
TEST_F(AscendUvmInterfaceTest, TestCopyRemoteToHost) {
  AscendUvmInterface& interface = AscendUvmInterface::GetInstance();
  // Allocate memory using AscendRemoteMemAdapter for destination
  void* dst_memory = mem_adapter_->AllocUnifiedMem(sizeof(int));
  ASSERT_NE(dst_memory, nullptr) << "Failed to allocate unified memory for destination";
  int* dst_data = reinterpret_cast<int*>(dst_memory);
  *dst_data = 0;

  // Allocate memory using AscendRemoteMemAdapter for source
  test_memory_ = mem_adapter_->AllocUnifiedMem(test_memory_size_);
  ASSERT_NE(test_memory_, nullptr) << "Failed to allocate unified memory for source";

  void* stream_ptr = reinterpret_cast<void*>(0x12345678);
  EXPECT_TRUE(interface.CopyRemoteToHost(test_memory_, dst_data, sizeof(int), stream_ptr));
  // Free the allocated memory
  mem_adapter_->FreeUnifiedMem(dst_memory);
}

// Test UpdateDeviceToRemote with invalid parameters
TEST_F(AscendUvmInterfaceTest, TestUpdateDeviceToRemoteInvalidParams) {
  AscendUvmInterface& interface = AscendUvmInterface::GetInstance();
  // Allocate memory using AscendRemoteMemAdapter
  test_memory_ = mem_adapter_->AllocUnifiedMem(test_memory_size_);
  ASSERT_NE(test_memory_, nullptr) << "Failed to allocate unified memory";

  void* stream_ptr = reinterpret_cast<void*>(0x12345678);

  // Test with null address
  EXPECT_FALSE(interface.UpdateDeviceToRemote(0, nullptr, test_memory_size_, stream_ptr));

  // Test with null stream pointer
  EXPECT_FALSE(interface.UpdateDeviceToRemote(0, test_memory_, test_memory_size_, nullptr));

  // Test with negative device ID
  EXPECT_FALSE(interface.UpdateDeviceToRemote(-1, test_memory_, test_memory_size_, stream_ptr));
}

// Test UpdateRemoteToDevice with invalid parameters
TEST_F(AscendUvmInterfaceTest, TestUpdateRemoteToDeviceInvalidParams) {
  AscendUvmInterface& interface = AscendUvmInterface::GetInstance();
  // Allocate memory using AscendRemoteMemAdapter
  test_memory_ = mem_adapter_->AllocUnifiedMem(test_memory_size_);
  ASSERT_NE(test_memory_, nullptr) << "Failed to allocate unified memory";

  void* stream_ptr = reinterpret_cast<void*>(0x12345678);

  // Test with null address
  EXPECT_FALSE(interface.UpdateRemoteToDevice(0, nullptr, test_memory_size_, stream_ptr));

  // Test with null stream pointer
  EXPECT_FALSE(interface.UpdateRemoteToDevice(0, test_memory_, test_memory_size_, nullptr));

  // Test with negative device ID
  EXPECT_FALSE(interface.UpdateRemoteToDevice(-1, test_memory_, test_memory_size_, stream_ptr));
}
}  // namespace ascend
}  // namespace device
}  // namespace mindspore