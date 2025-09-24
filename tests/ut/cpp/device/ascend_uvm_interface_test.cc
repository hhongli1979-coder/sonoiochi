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
#include "plugin/res_manager/ascend/symbol_interface/acl_rt_symbol.h"
#include "plugin/res_manager/ascend/symbol_interface/acl_symbol.h"
#include "plugin/res_manager/ascend/symbol_interface/symbol_utils.h"
#include "plugin/res_manager/ascend/mem_manager/ascend_uvm_interface.h"
#include "plugin/res_manager/ascend/mem_manager/ascend_remote_mem_adapter.h"
#include "uvm_dom_mng.h"
#include "acl/acl_rt.h"
#include "acl/acl.h"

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
  // Initialize variables for testing
  AscendRemoteMemAdapter* mem_adapter_ = nullptr;
  void* test_memory_ = nullptr;
  const size_t test_memory_size_ = 1024 * 1024; // 1MB for testing

  uint32_t device_id_ = 0;
  std::string dom_name_ = "test_dom";
  aclrtContext context_ = nullptr;
  aclrtStream stream_ = nullptr;

  void SetUp() override {
    // Initialize memory adapter for testing
    mem_adapter_ = &AscendRemoteMemAdapter::GetInstance();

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
  EXPECT_FALSE(interface.HasDeviceMem(device_id_, test_memory_));
  
  //Set uvm advise to remote or device.
  ASSERT_TRUE(mem_adapter_->SetUvmAdvise(test_memory_, test_memory_size_, true));

  EXPECT_FALSE(interface.HasDeviceMem(device_id_, test_memory_));
  EXPECT_TRUE(interface.HasDeviceMem(UVM_HOST_ID, test_memory_));

  // Free the allocated memory
  mem_adapter_->FreeUnifiedMem(test_memory_);
  test_memory_ = nullptr;

  // Allocate memory using AscendRemoteMemAdapter
  test_memory_ = mem_adapter_->AllocUnifiedMem(test_memory_size_);

  ASSERT_NE(test_memory_, nullptr);
  EXPECT_FALSE(interface.HasDeviceMem(device_id_, test_memory_));

  //Set uvm advise to remote or device.
  ASSERT_TRUE(mem_adapter_->SetUvmAdvise(test_memory_, test_memory_size_, false));
  
  EXPECT_TRUE(interface.HasDeviceMem(device_id_, test_memory_));
  EXPECT_FALSE(interface.HasDeviceMem(UVM_HOST_ID, test_memory_));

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

  EXPECT_FALSE(interface.IsUpdating(device_id_, test_memory_, test_memory_size_));
  //// TODO: Updating逻辑？返回true or false(后续Updating底层代码是否更新)
  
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

  ASSERT_TRUE(mem_adapter_->SetUvmAdvise(test_memory_, test_memory_size_, false));

  EXPECT_TRUE(interface.DetachDevice(device_id_, test_memory_, test_memory_size_, true, stream_));

  // Free the allocated memory
  mem_adapter_->FreeUnifiedMem(test_memory_);
  test_memory_ = nullptr;

  test_memory_ = mem_adapter_->AllocUnifiedMem(test_memory_size_);
  ASSERT_NE(test_memory_, nullptr) << "Failed to allocate unified memory";

  ASSERT_TRUE(mem_adapter_->SetUvmAdvise(test_memory_, test_memory_size_, false));

  EXPECT_TRUE(interface.DetachDevice(device_id_, test_memory_, test_memory_size_, false, stream_));

  // Free the allocated memory
  mem_adapter_->FreeUnifiedMem(test_memory_);
  test_memory_ = nullptr;
}

// Test edge cases for HasDeviceMem
TEST_F(AscendUvmInterfaceTest, TestHasDeviceMemEdgeCases) {
  AscendUvmInterface& interface = AscendUvmInterface::GetInstance();

  // Test with null pointer
  void* null_ptr = nullptr;

  try {
    interface.HasDeviceMem(device_id_, null_ptr);
    FAIL() << "Expected exception, but none was thrown"; // 若未抛出异常，会执行至此处，故标记测试失败
  } catch (const std::exception& e) {
    std::string errorMsg = e.what();
    EXPECT_NE(errorMsg.find("The pointer["), std::string::npos);
    EXPECT_NE(errorMsg.find("] is null."), std::string::npos);
  }

  // Allocate memory using AscendRemoteMemAdapter
  test_memory_ = mem_adapter_->AllocUnifiedMem(test_memory_size_);
  ASSERT_NE(test_memory_, nullptr) << "Failed to allocate unified memory";

  EXPECT_FALSE(interface.HasDeviceMem(device_id_, test_memory_));
  // Test with different device IDs
  EXPECT_FALSE(interface.HasDeviceMem(1, test_memory_));
  EXPECT_FALSE(interface.HasDeviceMem(7, test_memory_));
  EXPECT_FALSE(interface.HasDeviceMem(15, test_memory_));

  mem_adapter_->SetUvmAdvise(test_memory_, test_memory_size_, false); //DEVICE

  EXPECT_TRUE(interface.HasDeviceMem(device_id_, test_memory_));
  // Test with different device IDs
  EXPECT_FALSE(interface.HasDeviceMem(1, test_memory_));
  EXPECT_FALSE(interface.HasDeviceMem(7, test_memory_));
  EXPECT_FALSE(interface.HasDeviceMem(15, test_memory_));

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

  ASSERT_TRUE(mem_adapter_->SetUvmAdvise(test_memory_, test_memory_size_, false)); //Device
  EXPECT_TRUE(interface.HasDeviceMem(device_id_, test_memory_));

  EXPECT_TRUE(interface.UpdateDeviceToRemote(device_id_, test_memory_, test_memory_size_, stream_));
  //// TODO: 添加size_t offset, bool sync不同取值的测试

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

  ASSERT_TRUE(mem_adapter_->SetUvmAdvise(test_memory_, test_memory_size_, true));
  
  EXPECT_TRUE(interface.UpdateRemoteToDevice(device_id_, test_memory_, test_memory_size_, stream_));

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

  ASSERT_TRUE(mem_adapter_->SetUvmAdvise(test_memory_, test_memory_size_, false));
  EXPECT_FALSE(interface.HasDeviceMem(UVM_HOST_ID, test_memory_));
  
  EXPECT_TRUE(interface.CopyHostToRemote(&src_data, test_memory_, sizeof(src_data), stream_));

  // Free the allocated memory
  mem_adapter_->FreeUnifiedMem(test_memory_);
  test_memory_ = nullptr;
}

// Test CopyRemoteToHost
TEST_F(AscendUvmInterfaceTest, TestCopyRemoteToHost) {
  AscendUvmInterface& interface = AscendUvmInterface::GetInstance();
  // Allocate memory using AscendRemoteMemAdapter for destination
  // void* dst_memory = mem_adapter_->AllocUnifiedMem(sizeof(int));
  int dst_memory = 6;  // random number as destination address

  // Allocate memory using AscendRemoteMemAdapter for source
  test_memory_ = mem_adapter_->AllocUnifiedMem(test_memory_size_);
  ASSERT_NE(test_memory_, nullptr) << "Failed to allocate unified memory for source";

  ASSERT_TRUE(mem_adapter_->SetUvmAdvise(test_memory_, test_memory_size_, true));

  EXPECT_TRUE(interface.CopyRemoteToHost(test_memory_, &dst_memory, sizeof(int), stream_));

  // Free the allocated memory
  mem_adapter_->FreeUnifiedMem(test_memory_);
  test_memory_ = nullptr;
}

// Test UpdateDeviceToRemote with invalid parameters
TEST_F(AscendUvmInterfaceTest, TestUpdateDeviceToRemoteInvalidParams) {
  AscendUvmInterface& interface = AscendUvmInterface::GetInstance();

  // Allocate memory using AscendRemoteMemAdapter
  test_memory_ = mem_adapter_->AllocUnifiedMem(test_memory_size_);
  ASSERT_NE(test_memory_, nullptr) << "Failed to allocate unified memory";

  // Test with null address
  try {
    interface.UpdateDeviceToRemote(device_id_, nullptr, test_memory_size_, stream_);
    FAIL() << "Expected exception, but none was thrown";
  } catch (const std::exception& e) {
    std::string errorMsg = e.what();
    EXPECT_NE(errorMsg.find("The pointer["), std::string::npos);
    EXPECT_NE(errorMsg.find("] is null."), std::string::npos);
  }

  // Test with null stream pointer
  try {
    interface.UpdateDeviceToRemote(device_id_, test_memory_, test_memory_size_, nullptr);
    FAIL() << "Expected exception, but none was thrown";
  } catch (const std::exception& e) {
    std::string errorMsg = e.what();
    EXPECT_NE(errorMsg.find("The pointer["), std::string::npos);
    EXPECT_NE(errorMsg.find("] is null."), std::string::npos);
  }

  // Test with negative device ID
  EXPECT_FALSE(interface.UpdateDeviceToRemote(-1, test_memory_, test_memory_size_, stream_));

  // Free the allocated memory
  mem_adapter_->FreeUnifiedMem(test_memory_);
  test_memory_ = nullptr;
}

// Test UpdateRemoteToDevice with invalid parameters
TEST_F(AscendUvmInterfaceTest, TestUpdateRemoteToDeviceInvalidParams) {
  AscendUvmInterface& interface = AscendUvmInterface::GetInstance();

  // Allocate memory using AscendRemoteMemAdapter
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

  // Test with negative device ID
  // EXPECT_FALSE(interface.UpdateRemoteToDevice(-1, test_memory_, test_memory_size_, stream_));
  // device=-1是UpdateRemoteToDevice输入参数的默认值，因此UpdateRemoteToDevice仍然执行成功，返回True
  // HDK方面建议不要输入异常值，即不要输入-1，故本测试用例暂不启用

  // Free the allocated memory
  mem_adapter_->FreeUnifiedMem(test_memory_);
  test_memory_ = nullptr;
}
}  // namespace ascend
}  // namespace device
}  // namespace mindspore
