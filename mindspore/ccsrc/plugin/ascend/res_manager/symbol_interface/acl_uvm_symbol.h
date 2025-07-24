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
#ifndef MINDSPORE_CCSRC_TRANSFORM_SYMBOL_ACL_UVM_SYMBOL_H_
#define MINDSPORE_CCSRC_TRANSFORM_SYMBOL_ACL_UVM_SYMBOL_H_
#include <string>
#include "uvm_dom_mng.h"
#include "utils/dlopen_macro.h"
#include "acl/acl_rt.h"
namespace mindspore::device::ascend {
ORIGIN_METHOD_WITH_SIMU(halCreateDom, aclError, const char *, uint32_t);
ORIGIN_METHOD_WITH_SIMU(halDestroyDom, aclError, const char *, uint32_t);
ORIGIN_METHOD_WITH_SIMU(halDomAddProc, aclError, const char *, uint32_t);
ORIGIN_METHOD_WITH_SIMU(halDomDelProc, aclError, const char *, uint32_t);
ORIGIN_METHOD_WITH_SIMU(halUvmAllocManaged, aclError, void **const, const uint64_t);
ORIGIN_METHOD_WITH_SIMU(halUvmFreeManaged, aclError, const void *const)
ORIGIN_METHOD_WITH_SIMU(halUvmMemAdvise, aclError, const void *const, uint64_t, uint32_t, memManagedLocation)
ORIGIN_METHOD_WITH_SIMU(halUvmMemQuery, aclError, const void *const, uvm_query_info *)
ORIGIN_METHOD_WITH_SIMU(halUvmMemStatGet, aclError, uvm_mem_status_info *)
ORIGIN_METHOD_WITH_SIMU(halUvmPrefetch, aclError, const void *const, uint64_t, memManagedLocation, memManagedLocation)
ORIGIN_METHOD_WITH_SIMU(halUvmPrefetchAsync, aclError, void *const, uint64_t, memManagedLocation, memManagedLocation,
                        void *)
ORIGIN_METHOD_WITH_SIMU(halUvmIsPrefetching, aclError, void *const, uint64_t, memManagedLocation, bool *)
ORIGIN_METHOD_WITH_SIMU(halUvmWaitPrefetchFinished, aclError, void *const, memManagedLocation, void *)
ORIGIN_METHOD_WITH_SIMU(halUvmMemcpy, aclError, const void *const, const void *const, uint64_t, memManagedLocation,
                        memManagedLocation)
ORIGIN_METHOD_WITH_SIMU(halUvmMemcpyAsync, aclError, const void *const, const void *const, uint64_t, memManagedLocation,
                        memManagedLocation, void *)
ORIGIN_METHOD_WITH_SIMU(halUvmWaitMemcpyAsyncFinished, aclError, void *const, memManagedLocation, void *)
ORIGIN_METHOD_WITH_SIMU(halUvmFreePhyMemAsync, aclError, void *const, uint64_t, void *)
ORIGIN_METHOD_WITH_SIMU(halUvmFreePhyMem, aclError, void *const, uint32_t, uint64_t)
ORIGIN_METHOD_WITH_SIMU(halUvmMemset, aclError, void *, uint32_t, size_t)
ORIGIN_METHOD_WITH_SIMU(halUvmMemsetManagedAsync, aclError, void *const, uint64_t, uint64_t, void *)
void LoadAclUvmApiSymbol();
void LoadSimulationUvmApi();
}  // namespace mindspore::device::ascend

#endif  // MINDSPORE_CCSRC_TRANSFORM_SYMBOL_ACL_UVM_SYMBOL_H_
