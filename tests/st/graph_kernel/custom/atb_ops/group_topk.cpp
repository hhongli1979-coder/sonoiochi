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

using GroupTopkParam = atb::infer::GroupTopkParam;
// at::Tensor& npu_group_topk_out(const at::Tensor &self, int64_t k, int64_t group_num, int64_t n, at::Tensor &out)
BaseTensorPtr &npu_group_topk_out(const BaseTensorPtr &self, int64_t k, int64_t group_num, int64_t n,
                                  BaseTensorPtr &out) {
  GroupTopkParam GroupTopkParam;
  GroupTopkParam.groupNum = static_cast<int32_t>(group_num);
  GroupTopkParam.k = static_cast<int32_t>(k);
  GroupTopkParam.n = static_cast<uint16_t>(n);

  out = self;
  std::vector<int32_t> v(1024);
  std::iota(v.begin(), v.end(), 0);
  auto idx = std::make_shared<Tensor>(v);

  atb::Operation *op = nullptr;
  auto st = atb::CreateOperation(GroupTopkParam, &op);
  CHECK_ATB_RET(op, st, CreateOperation);

  // paramsetter.Input(self).Input(idx).Output(out);
  MsRunAtbOp(op, {self, idx}, {out});
  return out;
}

PYBIND11_MODULE(MS_EXTENSION_NAME, m) {
  m.def("npu_group_topk", &npu_group_topk_out, "GroupTopK", pybind11::arg("self"), pybind11::arg("k"),
        pybind11::arg("group_num"), pybind11::arg("n"), pybind11::arg("out"));
}
