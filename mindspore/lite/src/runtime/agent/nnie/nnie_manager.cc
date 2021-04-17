/**
 * Copyright 2021 Huawei Technologies Co., Ltd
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
#include "src/runtime/agent/nnie/nnie_manager.h"
#include "src/runtime/agent/nnie/nnie_common.h"
#include "src/runtime/agent/nnie/nnie_print.h"
#include "src/runtime/agent/nnie/nnie_memory.h"
#include "src/common/log_adapter.h"

namespace mindspore::lite {
int NNIEManager::Init(char *model_buf, int size) {
  memset(&nnie_cfg_, 0, sizeof(NnieRunCfg));
  if (NnieCommCreate(&nnie_cfg_, model_buf, size) != RET_OK) {
    NnieCommDelete(&nnie_cfg_.param_, &nnie_cfg_.model_);
    return RET_ERROR;
  }
  return RET_OK;
}

int NNIEManager::Run(std::vector<lite::Tensor *> outputs, unsigned int seg_id) {
  nnie_cfg_.run_idx_.seg_idx_ = seg_id;
  if (NnieCommRun(&nnie_cfg_)) {
    MS_LOG(ERROR) << "Nnie Run Fail!\n";
    return RET_ERROR;
  }
  if (GetOutputData(outputs)) {
    MS_LOG(ERROR) << "Get Output Data Fail!\n";
    return RET_ERROR;
  }
  return RET_OK;
}

void NNIEManager::Release() {
  // NniePrintReportResult(&nnie_cfg_.param_);
  NnieCommDelete(&nnie_cfg_.param_, &nnie_cfg_.model_);
}

int NNIEManager::GetOutputData(std::vector<lite::Tensor *> outputs) {
  int output_size = outputs.size();
  for (int i = 0; i < output_size; i++) {
    auto input_data_type = outputs[i]->data_type();
    if (input_data_type == kNumberTypeFloat32) {
      auto ptr = reinterpret_cast<float *>(outputs[i]->data_c());
      auto ptr_shape = outputs[i]->shape();
      if (NnieCommGetOutputData(&nnie_cfg_, ptr, ptr_shape.data(), ptr_shape.size(), i) != RET_OK) {
        return RET_ERROR;
      }
    } else {
      MS_LOG(ERROR) << "Unsupport DataType!\n";
      return RET_ERROR;
    }
  }
  return RET_OK;
}

int NNIEManager::FillData(std::vector<lite::Tensor *> inputs, unsigned int seg_id) {
  int input_size = inputs.size();
  if (seg_id >= nnie_cfg_.param_.model_->u32NetSegNum) {
    MS_LOG(ERROR) << "seg num err!\n";
    return RET_ERROR;
  }

  nnie_cfg_.run_idx_.seg_idx_ = seg_id;
  if ((input_size < 2) || (input_size - 1) != nnie_cfg_.param_.model_->astSeg[nnie_cfg_.run_idx_.seg_idx_].u16SrcNum) {
    MS_LOG(ERROR) << "Input Size Err!";
    return RET_ERROR;
  }

  for (int i = 0; i < (input_size - 1); i++) {
    auto input_data_type = inputs[i]->data_type();
    if ((input_data_type == kNumberTypeFloat32) || (input_data_type == kNumberTypeUInt8) ||
        (input_data_type == kNumberTypeInt8)) {
      auto ptr_shape = inputs[i]->shape();
      if (NnieCommFillData(&nnie_cfg_, inputs[i]->data_c(), input_data_type, ptr_shape.data(), ptr_shape.size(), i) !=
          RET_OK) {
        return RET_ERROR;
      }
    } else {
      MS_LOG(ERROR) << "Unsupport DataType!\n";
      return RET_ERROR;
    }
  }
  return RET_OK;
}
}  // namespace mindspore::lite
