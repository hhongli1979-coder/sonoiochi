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
#include "acl_uvm_symbol.h"
#include <string>
#include "symbol_utils.h"

namespace mindspore::device::ascend {
halCreateDomFunObj halCreateDom_ = nullptr;
halDestroyDomFunObj halDestroyDom_ = nullptr;
halDomAddProcFunObj halDomAddProc_ = nullptr;
halDomDelProcFunObj halDomDelProc_ = nullptr;
halUvmAllocManagedFunObj halUvmAllocManaged_ = nullptr;
halUvmFreeManagedFunObj halUvmFreeManaged_ = nullptr;
halUvmMemAdviseFunObj halUvmMemAdvise_ = nullptr;
halUvmMemQueryFunObj halUvmMemQuery_ = nullptr;
halUvmMemStatGetFunObj halUvmMemStatGet_ = nullptr;
halUvmPrefetchFunObj halUvmPrefetch_ = nullptr;
halUvmPrefetchAsyncFunObj halUvmPrefetchAsync_ = nullptr;
halUvmIsPrefetchingFunObj halUvmIsPrefetching_ = nullptr;
halUvmFreePhyMemFunObj halUvmFreePhyMem_ = nullptr;
halUvmWaitPrefetchFinishedFunObj halUvmWaitPrefetchFinished_ = nullptr;
halUvmMemcpyFunObj halUvmMemcpy_ = nullptr;
halUvmMemcpyAsyncFunObj halUvmMemcpyAsync_ = nullptr;
halUvmWaitMemcpyAsyncFinishedFunObj halUvmWaitMemcpyAsyncFinished_ = nullptr;
halUvmFreePhyMemAsyncFunObj halUvmFreePhyMemAsync_ = nullptr;
halUvmMemsetFunObj halUvmMemset_ = nullptr;
halUvmMemsetManagedAsyncFunObj halUvmMemsetManagedAsync_ = nullptr;

void LoadAclUvmApiSymbol() {
  std::string uvm_plugin_path = "/usr/lib64/libuvm.so";
  auto handler = GetLibHandler(uvm_plugin_path);
  if (handler == nullptr) {
    MS_LOG(WARNING) << "Dlopen " << uvm_plugin_path << " failed!" << dlerror();
    return;
  }
  halCreateDom_ = DlsymAscendFuncObj(halCreateDom, handler);
  halDestroyDom_ = DlsymAscendFuncObj(halDestroyDom, handler);
  halDomAddProc_ = DlsymAscendFuncObj(halDomAddProc, handler);
  halDomDelProc_ = DlsymAscendFuncObj(halDomDelProc, handler);
  halUvmAllocManaged_ = DlsymAscendFuncObj(halUvmAllocManaged, handler);
  halUvmFreeManaged_ = DlsymAscendFuncObj(halUvmFreeManaged, handler);
  halUvmMemStatGet_ = DlsymAscendFuncObj(halUvmMemStatGet, handler);
  halUvmMemAdvise_ = DlsymAscendFuncObj(halUvmMemAdvise, handler);
  halUvmMemQuery_ = DlsymAscendFuncObj(halUvmMemQuery, handler);
  halUvmPrefetch_ = DlsymAscendFuncObj(halUvmPrefetch, handler);
  halUvmPrefetchAsync_ = DlsymAscendFuncObj(halUvmPrefetchAsync, handler);
  halUvmFreePhyMem_ = DlsymAscendFuncObj(halUvmFreePhyMem, handler);
  halUvmIsPrefetching_ = DlsymAscendFuncObj(halUvmIsPrefetching, handler);
  halUvmWaitPrefetchFinished_ = DlsymAscendFuncObj(halUvmWaitPrefetchFinished, handler);
  halUvmMemcpy_ = DlsymAscendFuncObj(halUvmMemcpy, handler);
  halUvmMemcpyAsync_ = DlsymAscendFuncObj(halUvmMemcpyAsync, handler);
  halUvmWaitMemcpyAsyncFinished_ = DlsymAscendFuncObj(halUvmWaitMemcpyAsyncFinished, handler);
  halUvmFreePhyMemAsync_ = DlsymAscendFuncObj(halUvmFreePhyMemAsync, handler);
  halUvmMemset_ = DlsymAscendFuncObj(halUvmMemset, handler);
  halUvmMemsetManagedAsync_ = DlsymAscendFuncObj(halUvmMemsetManagedAsync, handler);
  MS_LOG(INFO) << "Load uvm api success!";
}

void LoadSimulationUvmApi() {
  ASSIGN_SIMU(halCreateDom);
  ASSIGN_SIMU(halDestroyDom);
  ASSIGN_SIMU(halDomAddProc);
  ASSIGN_SIMU(halDomDelProc);
  ASSIGN_SIMU(halUvmAllocManaged);
  ASSIGN_SIMU(halUvmFreeManaged);
  ASSIGN_SIMU(halUvmMemAdvise);
  ASSIGN_SIMU(halUvmMemQuery);
  ASSIGN_SIMU(halUvmMemStatGet);
  ASSIGN_SIMU(halUvmPrefetch);
  ASSIGN_SIMU(halUvmPrefetchAsync);
  ASSIGN_SIMU(halUvmIsPrefetching);
  ASSIGN_SIMU(halUvmWaitPrefetchFinished);
  ASSIGN_SIMU(halUvmMemcpy);
  ASSIGN_SIMU(halUvmMemcpyAsync);
  ASSIGN_SIMU(halUvmWaitMemcpyAsyncFinished);
  ASSIGN_SIMU(halUvmFreePhyMemAsync);
  ASSIGN_SIMU(halUvmFreePhyMem);
  ASSIGN_SIMU(halUvmMemset);
  ASSIGN_SIMU(halUvmMemsetManagedAsync);
}
}  // namespace mindspore::device::ascend
