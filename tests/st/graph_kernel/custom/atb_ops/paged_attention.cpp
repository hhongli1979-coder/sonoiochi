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

#include "ms_extension.h"
#include "atb_common.h"

using PagedAttentionParam = atb::infer::PagedAttentionParam;
// void npu_pagedattention(
//   const at::Tensor &query, const at::Tensor &keyCache, const c10::optional<at::Tensor> &valueCache, int64_t
//   kvHeadNum, int64_t headNum, double qkScale, const at::Tensor &blockTables, const at::Tensor &contextLens,
//   at::Tensor &attnOut, int64_t maskType, bool batchRunStatusEnable, int64_t quantType, int64_t outDataType, bool
//   hasQuantOffset, int64_t compressType, int64_t calcType, int64_t scaleType, int64_t inputLayout, int64_t
//   mlaVHeadSize)
void npu_pagedattention(const BaseTensorPtr &query, const BaseTensorPtr &keyCache,
                        const std::optional<BaseTensorPtr> &valueCache, int64_t kvHeadNum, int64_t headNum,
                        double qkScale, const BaseTensorPtr &blockTables, const BaseTensorPtr &contextLens,
                        BaseTensorPtr &attnOut, int64_t maskType, bool batchRunStatusEnable, int64_t quantType,
                        int64_t outDataType, bool hasQuantOffset, int64_t compressType, int64_t calcType,
                        int64_t scaleType, int64_t inputLayout, int64_t mlaVHeadSize) {
  PagedAttentionParam pagedparam;
  pagedparam.headNum = headNum;
  pagedparam.qkScale = qkScale;
  pagedparam.kvHeadNum = kvHeadNum;
  auto masktype = static_cast<PagedAttentionParam::MaskType>(maskType);
  pagedparam.maskType = masktype;
  pagedparam.batchRunStatusEnable = batchRunStatusEnable;
  auto quanttype = static_cast<PagedAttentionParam::QuantType>(quantType);
  pagedparam.quantType = quanttype;
  auto outdataType = static_cast<aclDataType>(outDataType);
  pagedparam.outDataType = outdataType;
  pagedparam.hasQuantOffset = hasQuantOffset;
  auto compresstype = static_cast<PagedAttentionParam::CompressType>(compressType);
  pagedparam.compressType = compresstype;
  auto calctype = static_cast<PagedAttentionParam::CalcType>(calcType);
  pagedparam.calcType = calctype;
  auto scaletype = static_cast<PagedAttentionParam::ScaleType>(scaleType);
  pagedparam.scaleType = scaletype;
  auto inputlayout = static_cast<atb::infer::InputLayout>(inputLayout);
  pagedparam.inputLayout = inputlayout;
  auto mlavHeadSize = static_cast<uint32_t>(mlaVHeadSize);
  pagedparam.mlaVHeadSize = mlavHeadSize;

  // ParamSetter paramsetter;
  // if (pagedparam.mlaVHeadSize > 0){
  //     paramsetter.Input(query)
  //         .Input(keyCache)
  //         .Input(blockTables)
  //         .Input(contextLens)
  //         .Output(attnOut);
  // } else {
  //     paramsetter.Input(query)
  //         .Input(keyCache)
  //         .Input(valueCache)
  //         .Input(blockTables)
  //         .Input(contextLens)
  //         .Output(attnOut);
  // }

  BaseTensorPtrList inputs, outputs{attnOut};
  if (pagedparam.mlaVHeadSize > 0) {
    inputs = BaseTensorPtrList{query, keyCache, blockTables, contextLens};
  } else {
    auto value_t = valueCache.has_value() ? valueCache.value() : nullptr;
    inputs = BaseTensorPtrList{query, keyCache, value_t, blockTables, contextLens};
  }
  atb::Operation *op = nullptr;
  auto st = atb::CreateOperation(pagedparam, &op);
  CHECK_ATB_RET(op, st, CreateOperation);
  MsRunAtbOp(op, inputs, outputs);
}

PYBIND11_MODULE(MS_EXTENSION_NAME, m) {
  m.def("npu_pagedattention", &npu_pagedattention, "PagedAttention", pybind11::arg("query"), pybind11::arg("keyCache"),
        pybind11::arg("valueCache"), pybind11::arg("kvHeadNum"), pybind11::arg("headNum"), pybind11::arg("qkScale"),
        pybind11::arg("blockTables"), pybind11::arg("contextLens"), pybind11::arg("attnOut"), pybind11::arg("maskType"),
        pybind11::arg("batchRunStatusEnable"), pybind11::arg("quantType"), pybind11::arg("outDataType"),
        pybind11::arg("hasQuantOffset"), pybind11::arg("compressType"), pybind11::arg("calcType"),
        pybind11::arg("scaleType"), pybind11::arg("inputLayout"), pybind11::arg("mlaVHeadSize"));
}
