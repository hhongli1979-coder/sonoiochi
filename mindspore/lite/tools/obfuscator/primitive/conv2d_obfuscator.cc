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

#include "primitive/conv2d_obfuscator.h"

namespace mindspore {
namespace lite {
int Conv2DObfuscator::TransformFromGenOP(mindspore::schema::PrimitiveT &primitive) {
  auto genOpParam = (schema::GenOPT *)primitive.value.value;
  auto conv2DParam = std::make_unique<schema::Conv2DFusionT>();
  if (conv2DParam == nullptr) {
    MS_LOG(ERROR) << "new op failed";
    return RET_ERROR;
  }
  conv2DParam->format = genOpParam->format;
  conv2DParam->activation_type = genOpParam->activation_type;
  conv2DParam->in_channel = genOpParam->in_channel;
  conv2DParam->out_channel = genOpParam->out_channel;
  for (size_t i = 0; i < genOpParam->kernel_size.size(); i++) conv2DParam->kernel_size.push_back(genOpParam->kernel_size[i]);
  for (size_t i = 0; i < genOpParam->stride.size(); i++) conv2DParam->stride.push_back(genOpParam->stride[i]);
  for (size_t i = 0; i < genOpParam->dilation.size(); i++) conv2DParam->dilation.push_back(genOpParam->dilation[i]);
  conv2DParam->pad_mode = genOpParam->pad_mode;
  for (size_t i = 0; i < genOpParam->pad_list.size(); i++) conv2DParam->pad_list.push_back(genOpParam->pad_list[i]);
  conv2DParam->group = genOpParam->group;

  primitive.value.type = schema::PrimitiveType_Conv2DFusion;
  primitive.value.value = conv2DParam.release();
  delete genOpParam;
  return RET_OK;
}

int Conv2DObfuscator::TransformToGenOP(std::unique_ptr<mindspore::schema::PrimitiveT> &primitive) {
  auto conv2DParam = (schema::Conv2DFusionT *)primitive->value.value;
  auto genOpParam = std::make_unique<schema::GenOPT>();
  if (genOpParam == nullptr) {
    MS_LOG(ERROR) << "new op failed";
    return RET_ERROR;
  }
  genOpParam->format = conv2DParam->format;
  genOpParam->activation_type = conv2DParam->activation_type;
  genOpParam->in_channel = conv2DParam->in_channel;
  genOpParam->out_channel = conv2DParam->out_channel;
  for (size_t i = 0; i < conv2DParam->kernel_size.size(); i++) genOpParam->kernel_size.push_back(conv2DParam->kernel_size[i]);
  for (size_t i = 0; i < conv2DParam->stride.size(); i++) genOpParam->stride.push_back(conv2DParam->stride[i]);
  for (size_t i = 0; i < conv2DParam->dilation.size(); i++) genOpParam->dilation.push_back(conv2DParam->dilation[i]);
  genOpParam->pad_mode = conv2DParam->pad_mode;
  for (size_t i = 0; i < conv2DParam->pad_list.size(); i++) genOpParam->pad_list.push_back(conv2DParam->pad_list[i]);
  genOpParam->mode = conv2DParam->mode;
  genOpParam->group = conv2DParam->group;

  primitive->value.type = schema::PrimitiveType_GenOP;
  primitive->value.value = genOpParam.release();
  delete conv2DParam;
  return RET_OK;
}

}  // namespace lite
}  // namespace mindspore
