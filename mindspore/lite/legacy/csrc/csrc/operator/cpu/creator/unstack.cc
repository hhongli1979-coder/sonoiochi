/**
 * Copyright 2019 Huawei Technologies Co., Ltd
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

#include "unstack.h"
#include "csrc/op_registry.h"

namespace mindspore {
namespace predict_c {
OpUnstack::OpUnstack(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs, const OpDef &opDef,
                     const InnerContext *ctx, const OpDesc &desc) {
  MS_LOGD("buildin ops: OpUnstack");
  auto param = opDef.attr_as_Unstack();
  axis_ = param->axis();
  num_ = param->num();
  thread_count_ = ctx->threadNum;
  name = opDef.name()->data();
  data_type_ = inputs[0]->GetDataType();
  real_axis = axis_ < 0 ? axis_ + inputs[0]->GetNDim() : axis_;
}

int OpUnstack::Init(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) {
  run_format_ = inputs[0]->GetFormat();
  auto dims = inputs[0]->GetDims();
  int axis_num = dims.at(real_axis);
  if (axis_num != num_ || axis_num != outputs.size()) {
    MS_LOGE("unstack invalid num paramter. node(%s), num(%d), axis num(%d), output size(%d)", name.c_str(), num_,
            axis_num, (int)outputs.size());
    return RET_ERROR;
  }

  in_stride = out_count = out_stride = axis_stride = 1;
  for (int i = 0; i < dims.size(); i++) {
    if (i > real_axis) {
      in_stride *= dims[i];
    }
    if (i == real_axis) {
      axis_stride = dims[i];
    }
    if (i < real_axis) {
      out_count *= dims[i];
    }
  }
  out_stride = in_stride * axis_stride;

  return RET_OK;
}

int OpUnstack::InferShape(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) {
  auto input = inputs[0];
  auto input_dims = input->GetDims();
  Vector<int64_t> output_dims;
  for (int i = 0; i < input->GetNDim(); i++) {
    if (i != real_axis) {
      output_dims.push_back(input_dims[i]);
    }
  }
  for (auto out : outputs) {
    out->SetDims(output_dims);
    out->SetFormat(input->GetFormat());
    out->SetDataType(input->GetDataType());
  }
  return RET_OK;
}

int OpUnstack::Execute(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) {
  PreExecute(inputs, outputs, run_format_);

  void *in = inputs[0]->GetData();

  Vector<void *> outs;
  for (auto out : outputs) {
    outs.push_back(out->GetData());
  }

  STATUS status;
  switch (data_type_) {
    case DataType_DT_UINT8: {
      status = DoUnstack<uint8_t>(in, outs);
    } break;
    case DataType_DT_INT32: {
      status = DoUnstack<int32_t>(in, outs);
    } break;
    case DataType_DT_FLOAT: {
      status = DoUnstack<float>(in, outs);
    } break;
    case DataType_DT_FLOAT16: {
      status = DoUnstack<int16_t>(in, outs);
    } break;
    case DataType_DT_INT8: {
      status = DoUnstack<int8_t>(in, outs);
    } break;
    case DataType_DT_UINT32: {
      status = DoUnstack<uint32_t>(in, outs);
    } break;
    default: {
      MS_LOGE("Unsupported dataType: %d", data_type_);
      return RET_ERROR;
    }
  }

  if (status != RET_OK) {
    MS_LOGE("unstack execute failed %d", status);
    return status;
  }

  PostExecute(inputs, outputs, run_format_);
  return RET_OK;
}

OpBase *UnstackCreate(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs, const OpDef &opDef,
                      const InnerContext *ctx, const OpDesc &desc) {
  auto *op = new (std::nothrow) OpUnstack(inputs, outputs, opDef, ctx, desc);
  if (op == nullptr) {
    MS_LOGE("new OpUnstack return nullptr");
    return nullptr;
  }
  auto ret = op->InferShape(inputs, outputs);
  if (ret != RET_OK) {
    MS_LOGE("OpUnstack InferShape Failed");
    return nullptr;
  }
  ret = op->Init(inputs, outputs);
  if (ret != RET_OK) {
    MS_LOGE("OpUnstack Init Failed");
    return nullptr;
  }
  return op;
}

REG_OP(kCPU, OpT_Unstack, UnstackCreate)
}  // namespace predict_c
}  // namespace mindspore