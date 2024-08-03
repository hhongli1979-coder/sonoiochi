/**
 * Copyright 2024 Huawei Technologies Co., Ltd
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
#include "plugin/device/ascend/transformer_boost/atb/llama_boost.h"

#include "acl/acl.h"

namespace mindspore {
namespace kernel {
LlamaBoostModelATB::LlamaBoostModelATB() : BoostBaseModel("ATB_LLAMA") {
  MS_LOG(INFO) << "model name :" << model_name_;
}

void *GetWorkSpace(const uint64_t bufferSize) {
  void *workspace = nullptr;
  if (bufferSize > 0) {
    aclrtMalloc(&workspace, bufferSize, ACL_MEM_MALLOC_HUGE_FIRST);
  }
  return workspace;
}

atb::Tensor CreateInternalTensorFromDesc(const atb::TensorDesc &tensorDesc) {
  atb::Tensor tensor;
  if (tensorDesc.shape.dimNum == 0) {
    MS_LOG(ERROR) << "tensor dim is 0";
  }
  return tensor;
}

void LlamaBoostModelATB::init(const std::vector<tensor::TensorPtr> &weight) { 
  MS_LOG(INFO) << "BoostModelATB::init";
  param_ = R"(
  {
  "rmsNormEps": 1e-05,
  "numAttentionHeadsPerRank": 32,
  "hiddenSizePerAttentionHead": 128,
  "numHiddenLayers": 32,
  "numKeyValueHeadsPerRank": 32,
  "skipWordEmbedding": false,
  "isFA": false,
  "isBF16": false,
  "packQuantType": [],
  "linearQuantType": [],
  "linearTransposeType": [],
  "isEmbeddingParallel": false,
  "isLmHeadParallel": true,
  "lmHeadTransposeType": 1,
  "supportSwiGLU": true,
  "kvQuant": false,
  "rank": 0,
  "worldSize": 1,
  "backend": "ccl",
  "rankTableFile": "",
  "positionEmbeddingType": "ROPE",
  "hiddenSize": 4096,
  "gemma": false,
  "enableAddNorm": false,
  "supportCompressHead": false,
  "isPrefill": true,
  "supportLcoc": true,
  "supportSpeculate": false
  }
  )";

  MS_LOG(INFO) << "model name: " << model_name_;
  MS_LOG(INFO) << "model param: " << param_;

  atb_model_= atb_speed::ModelFactory::CreateInstance("llama_parallel_DecoderModel", param_);
  if (atb_model_ == nullptr) {
    MS_LOG(ERROR) << "create atb model instance failed with param: " << param_;
    return;
  }

  int64_t atbStatus = 0;
  atbStatus = atb_model_->Init(&GetWorkSpace, &CreateInternalTensorFromDesc, nullptr);
  if (atbStatus != 0) {
    MS_LOG(ERROR) << "Init atb model instance failed with error code " << atbStatus;
    return;
  }
}

void LlamaBoostModelATB::forward(const std::vector<tensor::TensorPtr> &input, const std::vector<tensor::TensorPtr> &output) {
  MS_LOG(INFO) << "BoostModelATB::forward";
}
MS_BOOST_MODEL_FACTORY_REG(ATB_LLAMA, LlamaBoostModelATB);
}  // namespace kernel
}  // namespace mindspore
