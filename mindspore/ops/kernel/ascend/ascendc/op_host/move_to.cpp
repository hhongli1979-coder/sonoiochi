/**
 * Copyright 2024 Huawei Technologies Co., Ltd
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

#include <queue>

#include "move_to_tiling.h"
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

namespace {
constexpr int kIndex0 = 0;
constexpr uint64_t kBufferNum = 1;
constexpr uint64_t kAlignSize = 32;
} // namespace

namespace optiling {
static ge::graphStatus TilingFunc(gert::TilingContext *context) {
  const auto input = context->GetInputTensor(kIndex0);
  const auto input_num = input->GetShapeSize();
  const auto dtype = input->GetDataType();
  const auto type_size = ge::GetSizeByDataType(dtype);
  const auto input_length = type_size * input_num;
  const auto aligned_input_length = (input_length + kAlignSize - 1) / kAlignSize * kAlignSize;

  const auto platform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
  uint64_t core_num = platform.GetCoreNum();
  uint64_t ub_size = 0;
  platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ub_size);
  uint64_t buffer_size = (ub_size / kBufferNum) / kAlignSize * kAlignSize;

  core_num = core_num < aligned_input_length / kAlignSize ? core_num : aligned_input_length / kAlignSize;
  const auto small_core_data_length = aligned_input_length / kAlignSize / core_num * kAlignSize;
  const auto big_core_num = aligned_input_length / kAlignSize % core_num;

  MoveToTilingData tiling;
  tiling.set_core_num(core_num);
  tiling.set_buffer_num(kBufferNum);
  tiling.set_buffer_size(buffer_size);
  tiling.set_big_core_num(big_core_num);
  tiling.set_small_core_data_length(small_core_data_length);
  tiling.SaveToBuffer(context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity());
  context->SetBlockDim(core_num);
  context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());

  return ge::GRAPH_SUCCESS;
}

static ge::graphStatus CheckSupported(const ge::Operator &op, ge::AscendString &result) {
  std::string resultStr{};
  constexpr size_t input_num = 1;
  if (op.GetInputsSize() != input_num) {
    resultStr = R"({"ret_code": "1", "reason": "input num is not 7"})";
    result = ge::AscendString(resultStr.c_str());
    return ge::GRAPH_FAILED;
  }
  if (op.GetOutputsSize() != 1) {
    resultStr = R"({"ret_code": "1", "reason": "output num is not 1"})";
    result = ge::AscendString(resultStr.c_str());
    return ge::GRAPH_FAILED;
  }

  if (op.GetInputDesc(kIndex0).GetShape().GetShapeSize() != op.GetOutputDesc(kIndex0).GetShape().GetShapeSize()) {
    resultStr =
      R"({"ret_code": "1", "reason": "input dim is not supported, valid_seq_len, batch_index, seq_len_axis,
      new_max_seq_len and cur_max_seq_len dim must be 1."})";
    result = ge::AscendString(resultStr.c_str());
    return ge::GRAPH_FAILED;
  }

  return ge::GRAPH_SUCCESS;
}
} // namespace optiling

namespace ge {
static ge::graphStatus InferShape(gert::InferShapeContext *context) {
  const gert::Shape *input_shape = context->GetInputShape(0);
  gert::Shape *output_shape = context->GetOutputShape(0);
  *output_shape = *input_shape;
  return GRAPH_SUCCESS;
}

ge::graphStatus InferDataType(gert::InferDataTypeContext *context) {
  const ge::DataType datatype = context->GetInputDataType(0);
  context->SetOutputDataType(0, datatype);
  return GRAPH_SUCCESS;
}
} // namespace ge

namespace ops {
class MoveTo : public OpDef {
public:
  explicit MoveTo(const char *name) : OpDef(name) {
    this->Input("input")
        .ParamType(REQUIRED)
        .DataType({ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_INT8, ge::DT_INT16, ge::DT_INT32, ge::DT_UINT8, ge::DT_UINT16,
                   ge::DT_BF16})
        .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND,
                 ge::FORMAT_ND, ge::FORMAT_ND})
        .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND,
                             ge::FORMAT_ND, ge::FORMAT_ND});
    this->Output("output")
        .ParamType(REQUIRED)
        .DataType({ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_INT8, ge::DT_INT16, ge::DT_INT32, ge::DT_UINT8, ge::DT_UINT16,
                   ge::DT_BF16})
        .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND,
                 ge::FORMAT_ND, ge::FORMAT_ND})
        .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND,
                             ge::FORMAT_ND, ge::FORMAT_ND});

    this->SetInferShape(ge::InferShape);
    this->SetInferDataType(ge::InferDataType);
    this->AICore().SetTiling(optiling::TilingFunc);
    this->AICore().SetCheckSupport(optiling::CheckSupported);

    this->AICore()
        .AddConfig("ascend910").AddConfig("ascend910b").AddConfig("ascend310p").AddConfig("ascend910_93");
  }
};

OP_ADD(MoveTo);
} // namespace ops