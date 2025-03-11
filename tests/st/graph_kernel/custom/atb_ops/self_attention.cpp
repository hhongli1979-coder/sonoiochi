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

using SelfAttentionParam = atb::infer::SelfAttentionParam;
// void npu_selfattention(const at::Tensor &query, const at::Tensor &key, const at::Tensor &value, const
// c10::optional<at::Tensor> &mask, const at::Tensor &seqLen, const double scale, const int64_t headNum, const int64_t
// kvHeadNum, at::Tensor &out,
//     int64_t calcType, int64_t kernelType, int64_t clampType, int64_t maskType, int64_t kvcacheCfg, int64_t scaleType,
//     int64_t quantType, int64_t cacheType, int64_t outDataType, double qScale, bool batchRunStatusEnable, int64_t
//     isTriuMask, double clampMin, double clampMax, int64_t inputLayout, int64_t mlaVHeadSize, int64_t windowSize)
void npu_selfattention(const BaseTensorPtr &query, const BaseTensorPtr &key, const BaseTensorPtr &value,
                       const std::optional<BaseTensorPtr> &mask, const BaseTensorPtr &seqLen, const double scale,
                       const int64_t headNum, const int64_t kvHeadNum, BaseTensorPtr &out, int64_t calcType,
                       int64_t kernelType, int64_t clampType, int64_t maskType, int64_t kvcacheCfg, int64_t scaleType,
                       int64_t quantType, int64_t cacheType, int64_t outDataType, double qScale,
                       bool batchRunStatusEnable, int64_t isTriuMask, double clampMin, double clampMax,
                       int64_t inputLayout, int64_t mlaVHeadSize, int64_t windowSize) {
  SelfAttentionParam selfattentionparam;

  auto calctype = static_cast<SelfAttentionParam::CalcType>(calcType);
  selfattentionparam.calcType = calctype;
  auto kerneltype = static_cast<SelfAttentionParam::KernelType>(kernelType);
  selfattentionparam.kernelType = kerneltype;
  auto clamptype = static_cast<SelfAttentionParam::ClampType>(clampType);
  selfattentionparam.clampType = clamptype;
  auto masktype = static_cast<SelfAttentionParam::MaskType>(maskType);
  selfattentionparam.maskType = masktype;
  auto kvcachecfg = static_cast<SelfAttentionParam::KvCacheCfg>(kvcacheCfg);
  selfattentionparam.kvcacheCfg = kvcachecfg;
  auto scaletype = static_cast<SelfAttentionParam::ScaleType>(scaleType);
  selfattentionparam.scaleType = scaletype;
  auto quanttype = static_cast<SelfAttentionParam::QuantType>(quantType);
  selfattentionparam.quantType = quanttype;
  auto cachetype = static_cast<SelfAttentionParam::CacheType>(cacheType);
  selfattentionparam.cacheType = cachetype;
  auto outdataType = static_cast<aclDataType>(outDataType);
  selfattentionparam.outDataType = outdataType;
  selfattentionparam.headNum = headNum;
  selfattentionparam.kvHeadNum = kvHeadNum;
  selfattentionparam.qScale = qScale;
  selfattentionparam.qkScale = scale;
  selfattentionparam.batchRunStatusEnable = batchRunStatusEnable;
  selfattentionparam.isTriuMask = isTriuMask;
  selfattentionparam.clampMin = clampMin;
  selfattentionparam.clampMax = clampMax;
  auto inputlayout = static_cast<atb::infer::InputLayout>(inputLayout);
  selfattentionparam.inputLayout = inputlayout;
  selfattentionparam.mlaVHeadSize = mlaVHeadSize;
  selfattentionparam.windowSize = windowSize;

  BaseTensorPtrList inputs, outputs{out};
  if (!mask.has_value() && selfattentionparam.maskType == SelfAttentionParam::MASK_TYPE_UNDEFINED) {
    inputs = BaseTensorPtrList{query, key, value, seqLen};
  } else {
    auto mask_t = mask.has_value() ? mask.value() : nullptr;
    inputs = BaseTensorPtrList{query, key, value, mask_t, seqLen};
  }
  atb::Operation *op = nullptr;
  auto st = atb::CreateOperation(selfattentionparam, &op);
  CHECK_ATB_RET(op, st, CreateOperation);
  MsRunAtbOp(op, inputs, outputs);
}

PYBIND11_MODULE(MS_EXTENSION_NAME, m) {
  m.def("npu_selfattention", &npu_selfattention, "SelfAttention", pybind11::arg("query"), pybind11::arg("key"),
        pybind11::arg("value"), pybind11::arg("mask"), pybind11::arg("seqLen"), pybind11::arg("scale"),
        pybind11::arg("headNum"), pybind11::arg("kvHeadNum"), pybind11::arg("out"), pybind11::arg("calcType"),
        pybind11::arg("kernelType"), pybind11::arg("clampType"), pybind11::arg("maskType"), pybind11::arg("kvcacheCfg"),
        pybind11::arg("scaleType"), pybind11::arg("quantType"), pybind11::arg("cacheType"),
        pybind11::arg("outDataType"), pybind11::arg("qScale"), pybind11::arg("batchRunStatusEnable"),
        pybind11::arg("isTriuMask"), pybind11::arg("clampMin"), pybind11::arg("clampMax"), pybind11::arg("inputLayout"),
        pybind11::arg("mlaVHeadSize"), pybind11::arg("windowSize"));
}
