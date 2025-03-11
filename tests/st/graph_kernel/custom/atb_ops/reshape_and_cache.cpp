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

using ReshapeAndCacheParam = atb::infer::ReshapeAndCacheParam;

// void npu_reshapecache(const at::Tensor &key, const c10::optional<at::Tensor> &value,
//                       at::Tensor &keyCache, at::Tensor &valueCache, const at::Tensor &slotMapping,
//                       const int64_t compressType, const int64_t kvCacheCfg)
void reshape_and_cache(const BaseTensorPtr &key, const std::optional<BaseTensorPtr> &value, BaseTensorPtr &keyCache,
                       std::optional<BaseTensorPtr> &valueCache, const BaseTensorPtr &slotMapping,
                       const int64_t compressType, const int64_t kvCacheCfg) {
  ReshapeAndCacheParam reshapeparam;
  reshapeparam.compressType = static_cast<ReshapeAndCacheParam::CompressType>(compressType);
  reshapeparam.kvCacheCfg = static_cast<ReshapeAndCacheParam::KvCacheCfg>(kvCacheCfg);
  // reshapeparam.compressType = ReshapeAndCacheParam::COMPRESS_TYPE_UNDEFINED;
  // reshapeparam.kvCacheCfg = ReshapeAndCacheParam::K_CACHE_V_CACHE;
  BaseTensorPtrList inputs, outputs;
  if (reshapeparam.kvCacheCfg == ReshapeAndCacheParam::K_CACHE_V_CACHE) {
    auto val = value.has_value() ? value.value() : nullptr;
    auto vc = valueCache.has_value() ? valueCache.value() : nullptr;
    inputs = BaseTensorPtrList{key, val, keyCache, vc, slotMapping};
    outputs = BaseTensorPtrList{keyCache, vc};
  } else {
    inputs = BaseTensorPtrList{key, keyCache, slotMapping};
    outputs.push_back(keyCache);
  }
  atb::Operation *op = nullptr;
  auto st = atb::CreateOperation(reshapeparam, &op);
  CHECK_ATB_RET(op, st, CreateOperation);
  MsRunAtbOp(op, inputs, outputs);
}

PYBIND11_MODULE(MS_EXTENSION_NAME, m) {
  m.def("npu_reshapecache", &reshape_and_cache, "ReshapeAndCache", pybind11::arg("key"), pybind11::arg("value"),
        pybind11::arg("keyCache"), pybind11::arg("valueCache"), pybind11::arg("slotMapping"),
        pybind11::arg("compressType") = 0, pybind11::arg("kvCacheCfg") = 0);
}
