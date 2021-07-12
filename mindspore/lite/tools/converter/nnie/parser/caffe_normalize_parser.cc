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

#include "parser/caffe_normalize_parser.h"
#include <memory>
#include <vector>
#include "ops/custom.h"

namespace mindspore {
namespace lite {
ops::PrimitiveC *CaffeNormalizeParser::Parse(const caffe::LayerParameter &proto, const caffe::LayerParameter &weight) {
  auto prim = std::make_unique<ops::Custom>();
  prim->set_type("Normalize");

  const caffe::NormalizeParameter &normalize_param = proto.norm_param();
  bool across_spartial = true;
  bool channel_shared = true;
  float sqrt_a = 1.f;

  if (normalize_param.has_across_spatial()) {
    across_spartial = normalize_param.across_spatial();
  }
  if (normalize_param.has_channel_shared()) {
    channel_shared = normalize_param.channel_shared();
  }
  if (normalize_param.has_sqrt_a()) {
    sqrt_a = normalize_param.sqrt_a();
  }

  prim->AddAttr("across_spartial", MakeValue(static_cast<bool>(across_spartial)));
  prim->AddAttr("channel_shared", MakeValue(static_cast<bool>(channel_shared)));
  prim->AddAttr("sqrt_a", MakeValue(static_cast<float>(sqrt_a)));
  return prim.release();
}

CaffeNodeRegistrar g_caffeNormalizeParser("Normalize", new CaffeNormalizeParser());
}  // namespace lite
}  // namespace mindspore
