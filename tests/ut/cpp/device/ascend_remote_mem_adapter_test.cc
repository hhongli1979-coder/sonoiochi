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
#include "common/device_common_test.h"
#include "common/common_test.h"
#include "plugin/res_manager/ascend/symbol_interface/acl_rt_symbol.h"
#include "plugin/res_manager/ascend/symbol_interface/acl_uvm_symbol.h"
#include "plugin/res_manager/ascend/mem_manager/ascend_remote_mem_adapter.h"
#include "mindspore/ccsrc/plugin/res_manager/ascend/symbol_interface/acl_symbol.h"
#include "plugin/res_manager/ascend/ascend_res_manager.h"
#include "runtime/device/res_manager/hal_res_manager.h"
#include "runtime/device/res_manager/hal_res_base.h"
#include "plugin/res_manager/ascend/hal_manager/ascend_hal_manager.h"
#include "uvm_dom_mng.h"

#include "acl/acl_rt.h"
#include "acl/acl.h"
#include "acl/acl_rt_allocator.h"

#define CHECK_ACL(func, ...)                                                          \
    do {                                                                              \
      aclError __ret = CALL_ASCEND_API(func, ##VA_ARGS);                              \
      if (__ret != ACL_ERROR_NONE) {                                                  \
        MS_LOG(ERROR) << "failed to call " << #func << ", ret: " << __ret;            \
      }                                                                               \
    } while (0);                                            

namespace mindspore {
namespace device {
namespace ascend {
  static int32_t device_id_ = 0;
  static std::string dom_name_ = "testDom";
  static aclrtContext context_;
  static aclrtStream stream_ = nullptr;
class TestAscendRemoteMemAdapter : public UT::Common {
protected:
  static void SetUpTestCase(){
    static std::string ascend_path = "/data1/dingjinshan/Ascend/hdk_cann/ascend-toolkit/latest/aarch64-linux/";
    mindspore::device::ascend::LoadAclRtApiSymbol(ascend_path);
    mindspore::device::ascend::LoadAclApiSymbol(ascend_path);
    mindspore::device::ascend::LoadAclUvmApiSymbol();
    common::SetEnv("MS_DEV_ENABLE_REMOTE_MEMORY","1");
    auto ms_context = MsContext::GetInstance();
    MS_EXCEPTION_IF_NULL(ms_context);
    //device_id_ = ms_context->get_param<uint32_t>(MS_CTX_DEVICE_ID);

    CHECK_ACL(aclInit, nullptr);
    CHECK_ACL(aclrtSetDevice, device_id_);
    CHECK_ACL(aclrtCreateContext, &context_, device_id_);
    CHECK_ACL(aclrtCreateStream, &stream_);
    DelProcAndDestroyDom(dom_name_.data(), device_id_);
    CHECK_ACL(halCreateDom, dom_name_.data(), 0);
    CHECK_ACL(halDomAddProc,dom_name_.data(), device_id_);
}

  static void TearDownTestCase(){
    CHECK_ACL(halDomDelProc, dom_name_.data(), device_id_);
    CHECK_ACL(halDestroyDom, dom_name_.data(), 0);
    CHECK_ACL(aclrtDestroyStream, stream_);
    CHECK_ACL(aclrtDestroyContext, context_);
    CHECK_ACL(aclrtResetDevice, device_id_);
    CHECK_ACL(aclFinalize);
}

private:
  static void DelProcAndDestroyDom(const std::string dom_name, uint32_t device_id) {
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

  // Test allocation with small size
  void *ptr1 = adapter.AllocUnifiedMem(1024);
  EXPECT_NE(ptr1, nullptr);
  EXPECT_TRUE(adapter.FreeUnifiedMem(ptr1));

  // Test allocation with large size
  void *ptr2 = adapter.AllocUnifiedMem(10 * 1024 * 1024);
  EXPECT_NE(ptr2, nullptr);
  EXPECT_TRUE(adapter.FreeUnifiedMem(ptr2));

  // Test allocation with huge size
  void *ptr3 = adapter.AllocUnifiedMem(100 * 1024 * 1024);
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

  // Test AllocUnifiedMem and FreeUnifiedMem with invalid input 0
  try{
    void *ptr4 = adapter.AllocUnifiedMem(0);
    EXPECT_EQ(ptr4, nullptr);
    adapter.FreeUnifiedMem(ptr4);
    FAIL() << "Free Error";
  }catch(const std::exception& e){
    std::string errorMsg = e.what();
    EXPECT_NE(errorMsg.find("The pointer[addr] is null"), std::string::npos);
  }

  try{
    adapter.SetUvmAdvise(nullptr, 1024, true);
  }catch(const std::exception& error_advise_nullptr){
    std::string error_advise_nullptr_msg = error_advise_nullptr.what();
    EXPECT_NE(error_advise_nullptr_msg.find("The pointer[addr] is null"), std::string::npos);
  }

// Test SetUvmAdvise with zero size
  void *ptr5 = adapter.AllocUnifiedMem(1024);
  ASSERT_NE(ptr5, nullptr);
  EXPECT_TRUE(adapter.SetUvmAdvise(ptr5, 0, true));
  EXPECT_TRUE(adapter.FreeUnifiedMem(ptr5));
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

} // namespace ascend
} // namespace device
} // namespace mindspore