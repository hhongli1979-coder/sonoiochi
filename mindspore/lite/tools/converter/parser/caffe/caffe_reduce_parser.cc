/**
 * Copyright 2020 Huawei Technologies Co., Ltd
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

#include "tools/converter/parser/caffe/caffe_reduce_parser.h"
#include <memory>
#include <vector>
#include "c_ops/reduce.h"

namespace mindspore {
namespace lite {
mindspore::PrimitiveC *CaffeReduceParser::Parse(const caffe::LayerParameter &proto,
                                                const caffe::LayerParameter &weight) {
  auto primitive_c = new (std::nothrow) mindspore::Reduce();
  if (primitive_c == nullptr) {
    MS_LOG(ERROR) << "new Reduce failed";
    return nullptr;
  }
  // set_keep_dims is not need to be set
  //  return primitive_c;
  MS_LOG(ERROR) << "Reduce is not supported now";
  return nullptr;
}

CaffeNodeRegistrar g_caffeReduceParser("Reduction", new CaffeReduceParser());
}  // namespace lite
}  // namespace mindspore
