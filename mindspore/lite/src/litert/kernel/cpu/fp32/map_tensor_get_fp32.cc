/**
 * Copyright 2022 Huawei Technologies Co., Ltd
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

#include <algorithm>
#include "src/litert/kernel/cpu/fp32/map_tensor_get_fp32.h"
#include "src/extendrt/cxx_api/model/embedding_manager.h"
#include "schema/model_generated.h"
#include "src/litert/kernel_registry.h"

using mindspore::kernel::KERNEL_ARCH;
using mindspore::lite::KernelRegistrar;
using mindspore::lite::RET_ERROR;
using mindspore::lite::RET_OK;

namespace mindspore::kernel {
int MapTensorGetCPUKernel::Prepare() {
  CHECK_NOT_EQUAL_RETURN(in_tensors_.size(), C4NUM);
  CHECK_NOT_EQUAL_RETURN(out_tensors_.size(), 1);
  CHECK_NULL_RETURN(in_tensors_.at(FIRST_INPUT));  // key
  CHECK_NULL_RETURN(in_tensors_.at(FIRST_INPUT)->data());
  CHECK_NULL_RETURN(in_tensors_.at(SECOND_INPUT));  // value
  CHECK_NULL_RETURN(in_tensors_.at(SECOND_INPUT)->data());
  CHECK_NULL_RETURN(in_tensors_.at(THIRD_INPUT));  // status
  CHECK_NULL_RETURN(in_tensors_.at(THIRD_INPUT)->data());
  CHECK_NULL_RETURN(in_tensors_.at(FOURTH_INPUT));  // indices
  CHECK_NOT_EQUAL_RETURN(in_tensors_.at(FIRST_INPUT)->shape().size(), 1);
  CHECK_NOT_EQUAL_RETURN(in_tensors_.at(THIRD_INPUT)->shape().size(), 1);
  CHECK_NOT_EQUAL_RETURN(in_tensors_.at(FOURTH_INPUT)->shape().size(), 1);
  auto key_num = in_tensors_.at(FIRST_INPUT)->shape()[0];
  CHECK_NOT_EQUAL_RETURN(in_tensors_.at(SECOND_INPUT)->shape()[0], key_num);
  CHECK_NOT_EQUAL_RETURN(in_tensors_.at(THIRD_INPUT)->shape()[0], key_num);
  CHECK_NOT_EQUAL_RETURN(in_tensors_.at(FIRST_INPUT)->data_type(), kNumberTypeInt32);
  CHECK_NOT_EQUAL_RETURN(in_tensors_.at(SECOND_INPUT)->data_type(), kNumberTypeFloat32);
  CHECK_NOT_EQUAL_RETURN(in_tensors_.at(THIRD_INPUT)->data_type(), kNumberTypeInt32);
  CHECK_NOT_EQUAL_RETURN(in_tensors_.at(FOURTH_INPUT)->data_type(), kNumberTypeInt32);
  this->ms_context_->ebd_manager->UpdateTable(name_, in_tensors_.at(FIRST_INPUT)->data(),
                                              in_tensors_.at(SECOND_INPUT)->data(), in_tensors_.at(THIRD_INPUT)->data(),
                                              key_num, in_tensors_.at(SECOND_INPUT)->ElementsNum());
  return RET_OK;
}

int MapTensorGetCPUKernel::Run() {
  auto value_shape = in_tensors_.at(SECOND_INPUT)->shape();
  auto *ind_data = reinterpret_cast<int *>(in_tensors_[FOURTH_INPUT]->data());
  auto ind_num = in_tensors_.at(FOURTH_INPUT)->shape()[0];
  auto *out_data = reinterpret_cast<float *>(out_tensors_[FIRST_INPUT]->data());
  auto ebd_table = this->ms_context_->ebd_manager->GetTable(name_);
  const int data_size = static_cast<int64_t>(lite::DataTypeSize(out_tensors_.front()->data_type()));
  auto value_size = data_size;
  for (auto n : value_shape) {
    value_size *= n;
  }
  value_size /= value_shape[0];
  const int each_value_num = value_size / data_size;

  for (int i = 0; i < ind_num; ++i) {
    auto iter = ebd_table->find(ind_data[i]);
    if (iter != ebd_table->end()) {
      memcpy(out_data + i * each_value_num, iter->second, value_size);
    } else {
      return RET_ERROR;
    }
  }
  return RET_OK;
}

REG_KERNEL(kCPU, kNumberTypeInt32, PrimType_Inner_MapTensorGet, LiteKernelCreator<MapTensorGetCPUKernel>);
}  // namespace mindspore::kernel
