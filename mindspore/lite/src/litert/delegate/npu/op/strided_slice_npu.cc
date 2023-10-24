/**
 * Copyright 2020-2021 Huawei Technologies Co., Ltd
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

#include <memory>
#include <algorithm>
#include "src/litert/delegate/npu/op/strided_slice_npu.h"
#include "src/litert/delegate/npu/npu_converter_utils.h"
#include "src/litert/delegate/delegate_utils.h"

namespace mindspore::lite {
int StridedSliceNPUOp::IsSupport(const schema::Primitive *primitive, const std::vector<mindspore::MSTensor> &in_tensors,
                                 const std::vector<mindspore::MSTensor> &out_tensors) {
  // Only onnx StridedSlice has 5 in_tensors, of which the 4th input is axes and the 5th input is strides.
  if (in_tensors.size() == ONNX_INPUT_SIZE) {
    size_t size = in_tensors[STRIDE_INDEX].Shape()[0];
    MS_ASSERT(in_tensors[STRIDE_INDEX].Data());
    auto axes = reinterpret_cast<const int *>(in_tensors[STRIDE_INDEX].Data().get());
    axes_.resize(size);
    for (int i = 0; i < size; ++i) {
      // hiai::op::StridedSlice does not support setting axis,
      // so if axis not continuous,
      // the inputs 'begins', 'ends' and 'strides' must be constant, which should be adjusted according to axis.
      if (i != axes[i]) {
        axes_is_continuous_ = false;
        if (!in_tensors.at(BEGIN_INDEX).IsConst() || !in_tensors.at(END_INDEX).IsConst() ||
            !in_tensors.at(ONNX_STRIDE_INDEX).IsConst()) {
          MS_LOG(WARNING) << "Does not support setting axis, so the axis must be continuous.";
          return RET_NOT_SUPPORT;
        }
      }
      axes_[i] = axes[i];
    }
  }
  CHECK_LESS_RETURN(in_tensors.size(), 1);
  auto input_x = in_tensors.at(0);
  if (input_x.DataType() != DataType::kNumberTypeFloat32 || input_x.DataType() != DataType::kNumberTypeFloat16) {
    need_cast_ = true;
    MS_LOG(INFO) << "StridedSlice does not support input datatype other than FLOAT. Cast op will be inserted.";
  }
  return RET_OK;
}

int StridedSliceNPUOp::Init(const schema::Primitive *primitive, const std::vector<mindspore::MSTensor> &in_tensors,
                            const std::vector<mindspore::MSTensor> &out_tensors) {
  x_shape_ = in_tensors.at(0).Shape();
  strided_slice_ = new (std::nothrow) hiai::op::StridedSlice(name_);
  if (strided_slice_ == nullptr) {
    MS_LOG(ERROR) << "New stridedSlice npu operator for op " << name_ << " failed.";
    return RET_ERROR;
  }
  if (need_cast_) {
    in_cast_ = new (std::nothrow) hiai::op::CastT(name_ + "_in_cast");
    out_cast_ = new (std::nothrow) hiai::op::CastT(name_ + "_out_cast");
    if (in_cast_ == nullptr || out_cast_ == nullptr) {
      MS_LOG(ERROR) << "New activation npu operator for op " << name_ << " failed.";
      return RET_ERROR;
    }
  }
  auto strided_slice_prim = primitive->value_as_StridedSlice();
  if (strided_slice_prim == nullptr) {
    MS_LOG(ERROR) << "Get null primitive value for op ." << name_;
    return RET_ERROR;
  }
  begins_mask_ = strided_slice_prim->begin_mask();
  ends_mask_ = strided_slice_prim->end_mask();
  ellipsis_mask_ = strided_slice_prim->ellipsis_mask();
  new_axis_mask_ = strided_slice_prim->new_axis_mask();
  shrink_axis_mask_ = strided_slice_prim->shrink_axis_mask();
  return RET_OK;
}

hiai::op::Const *StridedSliceNPUOp::CreateConstNPUOp(const std::vector<int> &data_vec, const std::string &name) {
  auto ge_tensor = std::make_shared<ge::Tensor>();
  if (ge_tensor == nullptr) {
    MS_LOG(ERROR) << "New ge_tensor failed.";
    return nullptr;
  }
  ge::TensorDesc tensor_desc(ge::Shape({static_cast<int>(data_vec.size())}), ge::FORMAT_NCHW, ge::DT_INT32);
  ge_tensor->SetTensorDesc(tensor_desc);
  ge_tensor->SetData(reinterpret_cast<const uint8_t *>(data_vec.data()), data_vec.size() * sizeof(int));

  auto const_op = new (std::nothrow) hiai::op::Const(name);
  if (const_op == nullptr) {
    MS_LOG(ERROR) << "New Const Npu op: " << name << " failed.";
    return nullptr;
  }
  const_op->set_attr_value(ge_tensor);
  return const_op;
}

bool StridedSliceNPUOp::CreateConstNPUOpsWithAxes(const std::vector<MSTensor> &in_tensors) {
  auto begins = in_tensors.at(BEGIN_INDEX);
  auto ends = in_tensors.at(END_INDEX);
  auto strides = in_tensors.at(ONNX_STRIDE_INDEX);
  if (begins.ElementNum() != axes_.size() || ends.ElementNum() != axes_.size() ||
      strides.ElementNum() != axes_.size()) {
    MS_LOG(ERROR) << "The dimension of 'begins', 'ends', 'strides' and 'axes' must be consistent.";
    return false;
  }
  auto begins_data = reinterpret_cast<const int *>(begins.Data().get());
  auto ends_data = reinterpret_cast<const int *>(ends.Data().get());
  auto strides_data = reinterpret_cast<const int *>(strides.Data().get());
  std::vector<int> new_begins_vec(x_shape_.size(), {0});
  std::vector<int> new_ends_vec;
  std::transform(x_shape_.begin(), x_shape_.end(), std::back_inserter(new_ends_vec),
                 [](int64_t dim) { return static_cast<int>(dim); });
  std::vector<int> new_strides_vec(x_shape_.size(), {1});
  for (size_t i = 0; i < axes_.size(); i++) {
    new_begins_vec[axes_[i]] = begins_data[i];
    new_ends_vec[axes_[i]] = ends_data[i];
    new_strides_vec[axes_[i]] = strides_data[i];
  }
  begin_ = CreateConstNPUOp(new_begins_vec, begins.Name() + "_const");
  if (begin_ == nullptr) {
    MS_LOG(ERROR) << "Create Const NPU op: " << begins.Name() << "_const failed.";
    return false;
  }
  end_ = CreateConstNPUOp(new_ends_vec, ends.Name() + "_const");
  if (end_ == nullptr) {
    MS_LOG(ERROR) << "Create Const NPU op: " << ends.Name() << "_const failed.";
    return false;
  }
  strides_ = CreateConstNPUOp(new_strides_vec, strides.Name() + "_const");
  if (strides_ == nullptr) {
    MS_LOG(ERROR) << "Create Const NPU op:: " << strides.Name() << "_const failed.";
    return false;
  }
  return true;
}

int StridedSliceNPUOp::SetNPUInputs(const std::vector<mindspore::MSTensor> &in_tensors,
                                    const std::vector<mindspore::MSTensor> &out_tensors,
                                    const std::vector<ge::Operator *> &npu_inputs) {
  CHECK_LESS_RETURN(npu_inputs.size(), END_INDEX + 1);
  strided_slice_->set_attr_begin_mask(begins_mask_);
  strided_slice_->set_attr_ellipsis_mask(ellipsis_mask_);
  strided_slice_->set_attr_end_mask(ends_mask_);
  strided_slice_->set_attr_shrink_axis_mask(shrink_axis_mask_);
  strided_slice_->set_attr_new_axis_mask(new_axis_mask_);
  // StridedSliceV2 supports setting axes, but it will cause an endless loop.
  if (need_cast_) {
    in_cast_->set_input_x(*(npu_inputs[0]));
    CHECK_LESS_RETURN(in_tensors.size(), 1);
    in_cast_->set_attr_src_dtype(ConverterToNPUDataType(static_cast<DataType>(in_tensors[0].DataType())));
    in_cast_->set_attr_dst_dtype(ge::DT_FLOAT);
    strided_slice_->set_input_x(*in_cast_);
    out_cast_->set_input_x(*strided_slice_);
    out_cast_->set_attr_src_dtype(ge::DT_FLOAT);
    CHECK_LESS_RETURN(out_tensors.size(), 1);
    out_cast_->set_attr_dst_dtype(ConverterToNPUDataType(static_cast<DataType>(out_tensors[0].DataType())));
  } else {
    strided_slice_->set_input_x(*npu_inputs[0]);
  }
  if (axes_is_continuous_) {
    strided_slice_->set_input_begin(*npu_inputs[BEGIN_INDEX]);
    strided_slice_->set_input_end(*npu_inputs[END_INDEX]);

    // The strides position of onnx is the 5th, and the others are the 4th.
    if (npu_inputs.size() == ONNX_INPUT_SIZE) {
      CHECK_LESS_RETURN(npu_inputs.size(), ONNX_STRIDE_INDEX + 1);
      strided_slice_->set_input_strides(*npu_inputs[ONNX_STRIDE_INDEX]);
    } else {
      CHECK_LESS_RETURN(npu_inputs.size(), STRIDE_INDEX + 1);
      strided_slice_->set_input_strides(*npu_inputs[STRIDE_INDEX]);
    }
  } else {
    if (!CreateConstNPUOpsWithAxes(in_tensors)) {
      MS_LOG(ERROR) << "Create Const NPU Ops for 'begins', 'ends' and 'strides' failed in node: " << name_;
      return RET_ERROR;
    }
    strided_slice_->set_input_begin(*begin_);
    strided_slice_->set_input_end(*end_);
    strided_slice_->set_input_strides(*strides_);
  }
  return RET_OK;
}

ge::Operator *StridedSliceNPUOp::GetNPUOp() {
  if (need_cast_) {
    return this->out_cast_;
  } else {
    return this->strided_slice_;
  }
}

int StridedSliceNPUOp::HandleAxisAndConstantInputs(std::vector<mindspore::MSTensor *> *all_tensors) {
  if (inputs_.size() < MIN_INPUT_SIZE) {
    MS_LOG(ERROR) << "StridedSlice in tensors size < " << MIN_INPUT_SIZE;
    return RET_ERROR;
  }
  auto begin_tensor = inputs_.at(BEGIN_INDEX);
  int *begin = reinterpret_cast<int *>(begin_tensor.MutableData());
  MS_ASSERT(begin);
  AssistDataNHWC2NCHW<int>(begin, 1);
  auto end_tensor = inputs_.at(END_INDEX);
  int *end = reinterpret_cast<int *>(end_tensor.MutableData());
  MS_ASSERT(end);
  AssistDataNHWC2NCHW<int>(end, 1);
  auto stride_tensor = inputs_.at(STRIDE_INDEX);
  if (inputs_.size() == ONNX_INPUT_SIZE) {
    stride_tensor = inputs_.at(ONNX_STRIDE_INDEX);
  }
  int *stride = reinterpret_cast<int *>(stride_tensor.MutableData());
  MS_ASSERT(stride);
  AssistDataNHWC2NCHW<int>(stride, 1);
  begins_mask_ = MaskDataNHWC2NCHWBinary(begins_mask_);
  ends_mask_ = MaskDataNHWC2NCHWBinary(ends_mask_);
  ellipsis_mask_ = MaskDataNHWC2NCHWBinary(ellipsis_mask_);
  shrink_axis_mask_ = MaskDataNHWC2NCHWBinary(shrink_axis_mask_);
  new_axis_mask_ = MaskDataNHWC2NCHWBinary(new_axis_mask_);
  return RET_OK;
}

StridedSliceNPUOp::~StridedSliceNPUOp() {
  if (strided_slice_ != nullptr) {
    delete strided_slice_;
    strided_slice_ = nullptr;
  }
  if (in_cast_ != nullptr) {
    delete in_cast_;
    in_cast_ = nullptr;
  }
  if (out_cast_ != nullptr) {
    delete out_cast_;
    out_cast_ = nullptr;
  }
  if (begin_ != nullptr) {
    delete begin_;
    begin_ = nullptr;
  }
  if (end_ != nullptr) {
    delete end_;
    end_ = nullptr;
  }
  if (strides_ != nullptr) {
    delete strides_;
    strides_ = nullptr;
  }
}
}  // namespace mindspore::lite
