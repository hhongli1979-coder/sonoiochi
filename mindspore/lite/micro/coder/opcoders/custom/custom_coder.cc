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

#include <string>
#include <map>
#include "coder/opcoders/op_coder.h"
#include "coder/opcoders/file_collector.h"
#include "coder/opcoders/serializers/serializer.h"
#include "coder/opcoders/custom/custom_coder.h"
#include "coder/opcoders/op_coder_register.h"
#include "coder/registry/user_kernel_factory.h"
#include "src/common/prim_util.h"

using mindspore::schema::PrimitiveType_Custom;
#define MAX_TENSORS 16

namespace mindspore::lite::micro {
std::map<Tensor *, void *> CustomCoder::const_tensor_map_;

void CustomCoder::SerializePrim(const void *prim) {
  auto op = static_cast<const schema::Primitive *>(prim)->value_as_Custom();
  flatbuffers::FlatBufferBuilder fbb;
  std::vector<flatbuffers::Offset<schema::Attribute>> attrs;
  for (size_t i = 0; i < op->attr()->size(); ++i) {
    auto cur = op->attr()->Get(i);
    std::vector<uint8_t> data;
    data.assign(cur->data()->begin(), cur->data()->end());
    auto attr = schema::CreateAttribute(fbb, fbb.CreateString(cur->name()), fbb.CreateVector(data));
    attrs.emplace_back(attr);
  }
  auto custom_offset = schema::CreateCustom(fbb, fbb.CreateString(op->type()), fbb.CreateVector(attrs));
  fbb.Finish(custom_offset);
  auto buff = fbb.GetBufferPointer();
  auto len = fbb.GetSize();
  buff_ = reinterpret_cast<unsigned char *>(allocator_->Malloc(kNumberTypeUInt8, len, kOfflinePackWeight));
  memcpy_s(buff_, len, buff, len);
  buff_len_ = len;
}

int CustomCoder::Prepare(CoderContext *const context) {
  if (GetPrimitiveType(node_->primitive_) != PrimitiveType_Custom) {
    MS_LOG(ERROR) << "Primitive type should be custom";
    return RET_ERROR;
  }
  CoderKey key(target_, input_tensors_[0]->data_type(), PrimitiveType_Custom);
  auto result = UserKernelFactory::GetInstance()->FindUserKernel(key);
  if (result.empty()) {
    MS_LOG(ERROR) << "No user kernel register for custom op";
    return RET_ERROR;
  }
  header_ = result[0];
  function_ = result[1];
  SerializePrim(node_->primitive_);
  for (const auto &tensor : input_tensors_) {
    if (tensor->category() == Tensor::Category::CONST_TENSOR) {
      if (!const_tensor_map_.count(tensor)) {
        auto buff = allocator_->Malloc(kNumberTypeUInt8, tensor->Size(), kOfflinePackWeight);
        memcpy_s(buff, tensor->Size(), tensor->data(), tensor->Size());
        const_tensor_map_[tensor] = buff;
      }
    }
  }
  Configurator::GetInstance()->SetCustomFlag();
  return RET_OK;
}

int CustomCoder::TransformTensors(Serializer *code, std::string array_name, const std::vector<Tensor *> &tensors) {
  if (tensors.size() > MAX_TENSORS) {
    MS_LOG(ERROR) << "The number of tensors is too large";
    return RET_ERROR;
  }
  (*code) << "\t\tCustomTensor " << array_name << "[" << MAX_TENSORS << "];\n";
  for (size_t i = 0; i < tensors.size(); ++i) {
    if (tensors[i]->category() == Tensor::Category::CONST_TENSOR) {
      if (!const_tensor_map_.count(tensors[i])) {
        MS_LOG(ERROR) << "can't find the const tensor's runtime address";
        return RET_ERROR;
      }
      (*code) << "\t\t" << array_name << "[" << i
              << "].data_ = " << allocator_->GetRuntimeAddr(const_tensor_map_[tensors[i]]) << ";\n";
    } else {
      (*code) << "\t\t" << array_name << "[" << i << "].data_ = " << allocator_->GetRuntimeAddr(tensors[i]) << ";\n";
    }
    (*code) << "\t\t" << array_name << "[" << i << "].data_size_ = " << tensors[i]->Size() << ";\n";
    for (size_t j = 0; j < tensors[i]->shape().size(); ++j) {
      (*code) << "\t\t" << array_name << "[" << i << "].shape_[" << j << "] = " << tensors[i]->shape()[j] << ";\n";
    }
    (*code) << "\t\t" << array_name << "[" << i << "].shape_size_ = " << tensors[i]->shape().size() << ";\n";
    (*code) << "\t\t" << array_name << "[" << i << "].data_type_ = " << tensors[i]->data_type() << ";\n";
    (*code) << "\t\t" << array_name << "[" << i << "].format_ = " << tensors[i]->format() << ";\n";
    (*code) << "\t\tstrcpy(" << array_name << "[" << i << "].name_, "
            << "\"" << tensors[i]->tensor_name() << "\""
            << ");\n";
  }

  return RET_OK;
}

int CustomCoder::DoCode(CoderContext *const context) {
  Collect(context, {header_, "custom_tensor.h"}, {});
  Serializer code;
  MS_CHECK_RET_CODE(TransformTensors(&code, "inputs", input_tensors_), "Transform input tensors error!");
  MS_CHECK_RET_CODE(TransformTensors(&code, "outputs", output_tensors_), "Transform output tensors error!");
  code.CodeFunction(function_, "inputs", input_tensors_.size(), "outputs", output_tensors_.size(), buff_);
  context->AppendCode(code.str());
  return 0;
}

REG_OPERATOR_CODER(kAllTargets, kNumberTypeInt8, PrimitiveType_Custom, CPUOpCoderCreator<CustomCoder>)
REG_OPERATOR_CODER(kAllTargets, kNumberTypeUInt8, PrimitiveType_Custom, CPUOpCoderCreator<CustomCoder>)
REG_OPERATOR_CODER(kAllTargets, kNumberTypeFloat32, PrimitiveType_Custom, CPUOpCoderCreator<CustomCoder>)
}  // namespace mindspore::lite::micro
