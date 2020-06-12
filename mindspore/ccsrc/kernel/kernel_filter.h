/**
 * Copyright 2019 Huawei Technologies Co., Ltd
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

#ifndef MINDSPORE_CCSRC_KERNEL_KERNEL_FILTER_H_
#define MINDSPORE_CCSRC_KERNEL_KERNEL_FILTER_H_
#include "kernel/kernel_build_info.h"
#include "ir/anf.h"
#include <vector>
#include <memory>
namespace mindspore {
namespace kernel {
using KernelBuildInfoPtrList = std::vector<std::shared_ptr<kernel::KernelBuildInfo>>;
class KernelFilter {
 public:

  void FilterKernelInfo(const CNodePtr &cnode, KernelBuildInfoPtrList *kernel_info_list) const ;
  void FilterTbeKernelInfo(const CNodePtr &cnode,KernelBuildInfoPtrList *kernel_info_list) const ;
 private:
  void FilterKernelInfoByTbeCheckSupported(const CNodePtr &anf_node, KernelBuildInfoPtrList *kernel_info_list) const ;
  void FilterKernelInfoByCommonRules(const CNodePtr &anf_node, KernelBuildInfoPtrList *kernel_info_list) const;
  void FilterKernelInfoByInputAndOutputSize(const CNodePtr &anf_node, KernelBuildInfoPtrList *kernel_info_list) const;
  void FilterKernelInfoByBroadCastRules(const CNodePtr &anf_node, KernelBuildInfoPtrList *kernel_info_list) const;
  void FilterKernelInfoByReduceRules(const CNodePtr &anf_node, KernelBuildInfoPtrList *kernel_info_list) const;
};
}  // namespace kernel
}  // namespace mindspore
#endif  // MINDSPORE_KERNEL_FILTER_H_
