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

#include "mindspore/ccsrc/pyboost/customize/diff.h"

#include <algorithm>
#include <cstdint>
#include <iterator>
#include <memory>
#include <vector>

#include "mindspore/ops/ops_utils/op_constants.h"
#include "mindspore/ccsrc/pyboost/pyboost_utils.h"
#include "mindspore/ccsrc/pyboost/functions/auto_generate/functions.h"

namespace mindspore {
namespace kernel {
namespace pyboost {
namespace {
template <typename T>
tensor::BaseTensorPtr PrependAppendonDim(const BaseTensorPtr &input, const BaseTensorPtr &prepend,
                                         const BaseTensorPtr &append, const Int64ImmPtr &dim) {
  std::vector<BaseTensorPtr> cat_tensor;
  if(append == nullptr){
    cat_tensor.push_back(prepend);
  }
  cat_tensor.push_back(input);
  if(prepend == nullptr){
    cat_tensor.push_back(append);
  }
  return cat(cat_tensor, dim)
}
}  // namespace
tensor::BaseTensorPtr DiffCustomize(const std::shared_ptr<OpRunner> &op, const BaseTensorPtr &inputImm,
                                    const Int64ImmPtr &nImm, const Int64ImmPtr &dimImm, const BaseTensorPtr &prepend,
                                    const BaseTensorPtr &append) {
  auto dim = dimImm == nullptr ? std::make_shared<mindspore::Int64Imm>(-1) : dimImm;
  auto n = nImm == nullptr ? std::make_shared<mindspore::Int64Imm>(1) : nImm;
  auto input = nullptr;
  if(prepend != nullptr || append != nullptr){
    input = PrependAppendonDim(input, prepend, append, dim);
  }
  auto &input_shape = input->shape();
  auto out_len = input_shape[dim] - 1;
  auto is_bool = PyBoostUtils::IsBool(input);
  auto final_out = input;
  for(int i = 0; i < n->value(); ++i){
    if(is_bool){
      final_out = logical_xor(narrow(final_out, dim, std::make_shared<mindspore::Int64Imm>(1), out_len),
                              narrow(final_out, dim, std::make_shared<mindspore::Int64Imm>(0), out_len));
    } else{
      final_out = sub(narrow(final_out, dim, std::make_shared<mindspore::Int64Imm>(1), out_len),
                      narrow(final_out, dim, std::make_shared<mindspore::Int64Imm>(0), out_len));
    }
    if(out_len == 0){
      break;
    }
    out_len -= 1;
  }
  op->set_outputs({final_out});
  return op->output(0);
}
}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore
