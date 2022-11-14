/**
 * Copyright 2019-2022 Huawei Technologies Co., Ltd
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

#include "plugin/device/gpu/kernel/data/dataset_init_kernel.h"
#include <map>
#include <memory>
#include <algorithm>
#include "plugin/device/gpu/kernel/data/dataset_utils.h"
#include "kernel/common_utils.h"
#include "include/backend/data_queue/data_queue_mgr.h"
#include "plugin/device/gpu/hal/device/gpu_memory_allocator.h"
#include "include/common/utils/convert_utils.h"
#include "mindspore/core/ops/init_dataset_queue.h"

namespace mindspore {
namespace kernel {
using mindspore::device::DataQueueMgr;

DatasetInitKernelMod::DatasetInitKernelMod() : total_bytes_(0) {}

bool DatasetInitKernelMod::Init(const BaseOperatorPtr &base_operator, const std::vector<KernelTensorPtr> &inputs,
                                const std::vector<KernelTensorPtr> &outputs) {
  queue_name_ = GetValue<std::string>(base_operator->GetAttr("queue_name"));
  return true;
}

bool DatasetInitKernelMod::GetShapeAndTypeByBaseOperator(const BaseOperatorPtr &base_operator,
                                                         std::vector<std::vector<int>> *shapes,
                                                         std::vector<TypePtr> *types) {
  MS_EXCEPTION_IF_NULL(shapes);
  MS_EXCEPTION_IF_NULL(types);
  auto kernel_ptr = std::make_shared<ops::InitDataSetQueue>(base_operator->GetPrim());
  if (kernel_ptr == nullptr) {
    MS_LOG(ERROR) << "InitDataSetQueue kernel ptr dose not exist.";
    return false;
  }
  std::vector<std::vector<int64_t>> shapes_me = kernel_ptr->get_shapes();
  (void)std::transform(shapes_me.begin(), shapes_me.end(), std::back_inserter(*shapes),
                       [](const std::vector<int64_t> &values) {
                         std::vector<int> shape;
                         (void)std::transform(values.begin(), values.end(), std::back_inserter(shape),
                                              [](const int64_t &value) { return static_cast<int>(value); });
                         // Empty means scalar. Push one elements for bytes calculation.
                         if (shape.empty()) {
                           shape.push_back(1);
                         }
                         return shape;
                       });

  *types = kernel_ptr->get_types();
  if (shapes->size() != types->size()) {
    MS_LOG(ERROR) << "Invalid shapes: " << *shapes << ", types: " << *types;
    return false;
  }
  return true;
}

int DatasetInitKernelMod::Resize(const BaseOperatorPtr &base_operator, const std::vector<KernelTensorPtr> &inputs,
                                 const std::vector<KernelTensorPtr> &outputs,
                                 const std::map<uint32_t, tensor::TensorPtr> &) {
  auto ret = KernelMod::Resize(base_operator, inputs, outputs);
  if (ret != KRET_OK) {
    return ret;
  }

  std::vector<std::vector<int>> shapes;
  std::vector<TypePtr> types;
  bool res = GetShapeAndTypeByBaseOperator(base_operator, &shapes, &types);
  if (!res) {
    return KRET_RESIZE_FAILED;
  }

  for (auto item : types) {
    MS_EXCEPTION_IF_NULL(item);
  }
  for (size_t i = 0; i < shapes.size(); i++) {
    int unit = UnitSizeInBytes(types[i]->type_id());
    int nums = ElementNums(shapes[i]);
    int bytes = unit * nums;
    shapes_.push_back(bytes);
    total_bytes_ += bytes;
  }

  return KRET_OK;
}

bool DatasetInitKernelMod::Launch(const std::vector<AddressPtr> &, const std::vector<AddressPtr> &,
                                  const std::vector<AddressPtr> &, void *) {
  auto status = DataQueueMgr::GetInstance().Create(queue_name_, shapes_, buffer_q_capacity_);
  if (status != device::DataQueueStatus::SUCCESS) {
    MS_LOG(EXCEPTION) << "For '" << kernel_name_ << "', init Dataset Failed, status:" << status;
  }

  return true;
}
}  // namespace kernel
}  // namespace mindspore
