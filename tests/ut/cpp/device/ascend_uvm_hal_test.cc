/**

Copyright 2025 Huawei Technologies Co., Ltd
Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at
http://www.apache.org/licenses/LICENSE-2.0
Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
*/
#include <cstdlib>
#include <memory>
#include "common/common_test.h"
#include "plugin/ascend/res_manager/symbol_interface/acl_uvm_symbol.h"
#include "plugin/ascend/res_manager/symbol_interface/acl_rt_symbol.h"
#include "plugin/ascend/res_manager/symbol_interface/acl_symbol.h"
#include "plugin/ascend/res_manager/symbol_interface/symbol_utils.h"
#include "plugin/ascend/res_manager/mem_manager/ascend_uvm_interface.h"
#include "plugin/ascend/res_manager/mem_manager/ascend_remote_mem_adapter.h"
#include "uvm_dom_mng.h"
#include "acl/acl_rt.h"
#include "acl/acl.h"


#define CHECK_ACL(func, ...)                                                        \
    do {                                                                            \
      aclError ret = CALL_ASCEND_API(func, ##__VA_ARGS__);                          \
      if (ret != ACL_ERROR_NONE) {                                                  \
        MS_LOG(ERROR) << "failed to call " << #func << ", ret: " << ret;            \
      }                                                                             \
    } while (0);     

namespace mindspore {
namespace device {
namespace ascend {
  static int32_t device_id_ = 0;
  static std::string dom_name_ = "testDom";
  static aclrtContext context_ = nullptr;
  static aclrtStream stream_ = nullptr;
  static std::string ascend_path = "/data1/dingjinshan/Ascend/hdk_cann/ascend-toolkit/latest/aarch64-linux/";
  static void* test_memory_ = nullptr;
  static const size_t test_memory_size_ = 1024 * 1024;
  static AscendRemoteMemAdapter* mem_adapter_ = nullptr;

class AscendUvmInterfaceTest : public UT::Common {
protected:
  static void SetUpTestCase() {
    mem_adapter_ = &AscendRemoteMemAdapter::GetInstance();
    mindspore::device::ascend::LoadAclApiSymbol(ascend_path);
    mindspore::device::ascend::LoadAclRtApiSymbol(ascend_path);
    mindspore::device::ascend::LoadAclUvmApiSymbol();
    CHECK_ACL(aclInit, nullptr);
    CHECK_ACL(aclrtSetDevice, device_id_);
    CHECK_ACL(aclrtCreateContext, &context_, device_id_);
    CHECK_ACL(aclrtCreateStream, &stream_);
    CHECK_ACL(halCreateDom, dom_name_.data(), 0);
    CHECK_ACL(halDomAddProc, dom_name_.data(), device_id_);
  }

  static void TearDownTestCase() {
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
};

/// Feature: AscendUvmInterface
/// Description: Test singleton pattern
/// Expectation: Return same instance for multiple GetInstance calls
TEST_F(AscendUvmInterfaceTest, TestSingleton) {
  auto& instance1 = AscendUvmInterface::GetInstance();
  auto& instance2 = AscendUvmInterface::GetInstance();
  ASSERT_EQ(&instance1, &instance2);
}

/// Feature: AscendUvmInterface
/// Description: Test HasDeviceMem
/// Expectation: Return true for valid parameters
TEST_F(AscendUvmInterfaceTest, TestHasDeviceMem) {
  AscendUvmInterface& interface = AscendUvmInterface::GetInstance();

  test_memory_ = mem_adapter_->AllocUnifiedMem(test_memory_size_);
  ASSERT_NE(test_memory_, nullptr);
  EXPECT_FALSE(interface.HasDeviceMem(device_id_, test_memory_));
  (void)mem_adapter_->SetUvmAdvise(test_memory_, test_memory_size_, true);
  EXPECT_FALSE(interface.HasDeviceMem(device_id_, test_memory_));
  EXPECT_TRUE(interface.HasDeviceMem(UVM_HOST_ID, test_memory_));
  mem_adapter_->FreeUnifiedMem(test_memory_);
  test_memory_ = nullptr;

  test_memory_ = mem_adapter_->AllocUnifiedMem(test_memory_size_);
  ASSERT_NE(test_memory_, nullptr);
  EXPECT_FALSE(interface.HasDeviceMem(device_id_, test_memory_));
  (void)mem_adapter_->SetUvmAdvise(test_memory_, test_memory_size_, false);
  EXPECT_TRUE(interface.HasDeviceMem(device_id_, test_memory_));
  EXPECT_FALSE(interface.HasDeviceMem(UVM_HOST_ID, test_memory_));
  mem_adapter_->FreeUnifiedMem(test_memory_);
  test_memory_ = nullptr;
}

/// Feature: AscendUvmInterface
/// Description: Test HUpdating
/// Expectation: Return true for valid parameters
TEST_F(AscendUvmInterfaceTest, TestIsUpdating) {
  AscendUvmInterface& interface = AscendUvmInterface::GetInstance();
  test_memory_ = mem_adapter_->AllocUnifiedMem(test_memory_size_);
  ASSERT_NE(test_memory_, nullptr) << "Failed to allocate unified memory";
  EXPECT_FALSE(interface.IsUpdating(device_id_, test_memory_, test_memory_size_));
  mem_adapter_->FreeUnifiedMem(test_memory_);
  test_memory_ = nullptr;
}

/// Feature: AscendUvmInterface
/// Description: Test DetachDeviceValidParams
/// Expectation: Return true for valid parameters
TEST_F(AscendUvmInterfaceTest, TestDetachDeviceValidParams) {
  AscendUvmInterface& interface = AscendUvmInterface::GetInstance();

  test_memory_ = mem_adapter_->AllocUnifiedMem(test_memory_size_);
  ASSERT_NE(test_memory_, nullptr) << "Failed to allocate unified memory";
  (void)mem_adapter_->SetUvmAdvise(test_memory_, test_memory_size_, false);
  EXPECT_TRUE(interface.DetachDevice(device_id_, test_memory_, test_memory_size_, true, stream_));
  mem_adapter_->FreeUnifiedMem(test_memory_);
  test_memory_ = nullptr;

  test_memory_ = mem_adapter_->AllocUnifiedMem(test_memory_size_);
  ASSERT_NE(test_memory_, nullptr) << "Failed to allocate unified memory";
  (void)mem_adapter_->SetUvmAdvise(test_memory_, test_memory_size_, false);
  EXPECT_TRUE(interface.DetachDevice(device_id_, test_memory_, test_memory_size_, false, stream_));
  mem_adapter_->FreeUnifiedMem(test_memory_);
  test_memory_ = nullptr;
}

/// Feature: AscendUvmInterface
/// Description: Test HasDeviceMem
/// Expectation: Handle edge cases gracefully
TEST_F(AscendUvmInterfaceTest, TestHasDeviceMemEdgeCases) {
  AscendUvmInterface& interface = AscendUvmInterface::GetInstance();
  void* null_ptr = nullptr;

  try {
    interface.HasDeviceMem(device_id_, null_ptr);
    FAIL() << "Expected exception, but none was thrown";
  } catch (const std::exception& e) {
    std::string errorMsg = e.what();
    EXPECT_NE(errorMsg.find("The pointer["), std::string::npos);
    EXPECT_NE(errorMsg.find("] is null."), std::string::npos);
  }

  test_memory_ = mem_adapter_->AllocUnifiedMem(test_memory_size_);
  ASSERT_NE(test_memory_, nullptr) << "Failed to allocate unified memory";
  EXPECT_FALSE(interface.HasDeviceMem(device_id_, test_memory_));
  
  (void)mem_adapter_->SetUvmAdvise(test_memory_, test_memory_size_, false);
  EXPECT_TRUE(interface.HasDeviceMem(device_id_, test_memory_));
  EXPECT_FALSE(interface.HasDeviceMem(1, test_memory_));
  EXPECT_FALSE(interface.HasDeviceMem(7, test_memory_));
  EXPECT_FALSE(interface.HasDeviceMem(15, test_memory_));

  mem_adapter_->FreeUnifiedMem(test_memory_);
  test_memory_ = nullptr;
}

/// Feature: AscendUvmInterface
/// Description: Test UpdateDeviceToRemote
/// Expectation: Return true for valid parameters
TEST_F(AscendUvmInterfaceTest, TestUpdateDeviceToRemote) {
  AscendUvmInterface& interface = AscendUvmInterface::GetInstance();
  test_memory_ = mem_adapter_->AllocUnifiedMem(test_memory_size_);
  ASSERT_NE(test_memory_, nullptr) << "Failed to allocate unified memory";
  (void)mem_adapter_->SetUvmAdvise(test_memory_, test_memory_size_, false);
  EXPECT_TRUE(interface.HasDeviceMem(device_id_, test_memory_));
  EXPECT_TRUE(interface.UpdateDeviceToRemote(device_id_, test_memory_, test_memory_size_, stream_));
  mem_adapter_->FreeUnifiedMem(test_memory_);
  test_memory_ = nullptr;
}

/// Feature: AscendUvmInterface
/// Description: Test UpdateRemoteToDevice
/// Expectation: Return true for valid parameters
TEST_F(AscendUvmInterfaceTest, TestUpdateRemoteToDevice) {
  AscendUvmInterface& interface = AscendUvmInterface::GetInstance();
  test_memory_ = mem_adapter_->AllocUnifiedMem(test_memory_size_);
  ASSERT_NE(test_memory_, nullptr) << "Failed to allocate unified memory";
  ASSERT_TRUE(mem_adapter_->SetUvmAdvise(test_memory_, test_memory_size_, true));
  EXPECT_TRUE(interface.UpdateRemoteToDevice(device_id_, test_memory_, test_memory_size_, stream_));
  mem_adapter_->FreeUnifiedMem(test_memory_);
  test_memory_ = nullptr;
}

/// Feature: AscendUvmInterface
/// Description: Test CopyHostToRemote
/// Expectation: Return true for valid parameters
TEST_F(AscendUvmInterfaceTest, TestCopyHostToRemote) {
  AscendUvmInterface& interface = AscendUvmInterface::GetInstance();
  int src_data = 42;
  test_memory_ = mem_adapter_->AllocUnifiedMem(test_memory_size_);
  ASSERT_NE(test_memory_, nullptr) << "Failed to allocate unified memory for destination";
  ASSERT_TRUE(mem_adapter_->SetUvmAdvise(test_memory_, test_memory_size_, false));
  EXPECT_FALSE(interface.HasDeviceMem(UVM_HOST_ID,test_memory_));
  EXPECT_TRUE(interface.CopyHostToRemote(&src_data, test_memory_, sizeof(src_data), stream_));
  mem_adapter_->FreeUnifiedMem(test_memory_);
  test_memory_ = nullptr;
}

/// Feature: AscendUvmInterface
/// Description: Test tCopyRemoteToHost
/// Expectation: Return true for valid parameters
TEST_F(AscendUvmInterfaceTest, TestCopyRemoteToHost) {
  AscendUvmInterface& interface = AscendUvmInterface::GetInstance();
  int dst_memory = 6;
  test_memory_ = mem_adapter_->AllocUnifiedMem(test_memory_size_);
  ASSERT_NE(test_memory_, nullptr) << "Failed to allocate unified memory for source";
  ASSERT_TRUE(mem_adapter_->SetUvmAdvise(test_memory_, test_memory_size_, true));
  EXPECT_TRUE(interface.CopyRemoteToHost(test_memory_, &dst_memory, sizeof(int), stream_));
  mem_adapter_->FreeUnifiedMem(test_memory_);
  test_memory_ = nullptr;
}

/// Feature: AscendUvmInterface
/// Description: Test UpdateDeviceToRemote
/// Expectation: Handle edge cases gracefully
TEST_F(AscendUvmInterfaceTest, TestUpdateDeviceToRemoteInvalidParams) {
  AscendUvmInterface& interface = AscendUvmInterface::GetInstance();
  test_memory_ = mem_adapter_->AllocUnifiedMem(test_memory_size_);
  ASSERT_NE(test_memory_, nullptr) << "Failed to allocate unified memory";
  try {
    interface.UpdateDeviceToRemote(device_id_, nullptr, test_memory_size_, stream_);
  } catch (const std::exception& e) {
    std::string errorMsg = e.what();
    EXPECT_NE(errorMsg.find("The pointer["), std::string::npos);
    EXPECT_NE(errorMsg.find("] is null."), std::string::npos);
  }
  try {
    interface.UpdateDeviceToRemote(device_id_, test_memory_, test_memory_size_, nullptr);
  } catch (const std::exception& e) {
    std::string errorMsg = e.what();
    EXPECT_NE(errorMsg.find("The pointer["), std::string::npos);
    EXPECT_NE(errorMsg.find("] is null."), std::string::npos);
  }
  EXPECT_FALSE(interface.UpdateDeviceToRemote(-1, test_memory_, test_memory_size_, stream_));
  mem_adapter_->FreeUnifiedMem(test_memory_);
  test_memory_ = nullptr;
}

/// Feature: AscendUvmInterface
/// Description: Test UpdateRemoteToDevice
/// Expectation: Handle edge cases gracefully
TEST_F(AscendUvmInterfaceTest, TestUpdateRemoteToDeviceInvalidParams) {
  AscendUvmInterface& interface = AscendUvmInterface::GetInstance();
  test_memory_ = mem_adapter_->AllocUnifiedMem(test_memory_size_);
  ASSERT_NE(test_memory_, nullptr) << "Failed to allocate unified memory";
  ASSERT_TRUE(mem_adapter_->SetUvmAdvise(test_memory_, test_memory_size_, true));

  try {
    interface.UpdateRemoteToDevice(device_id_, nullptr, test_memory_size_, stream_);
    FAIL() << "Expected exception, but none was thrown";
  } catch (const std::exception& e) {
    std::string errorMsg = e.what();
    EXPECT_NE(errorMsg.find("The pointer["), std::string::npos);
    EXPECT_NE(errorMsg.find("] is null."), std::string::npos);
  }

  try {
    interface.UpdateRemoteToDevice(device_id_, test_memory_, test_memory_size_, nullptr);
    FAIL() << "Expected exception, but none was thrown";
  } catch (const std::exception& e) {
    std::string errorMsg = e.what();
    EXPECT_NE(errorMsg.find("The pointer["), std::string::npos);
    EXPECT_NE(errorMsg.find("] is null."), std::string::npos);
  }
  mem_adapter_->FreeUnifiedMem(test_memory_);
  test_memory_ = nullptr;
}
} // namespace ascend
} // namespace device
} // namespace mindspore