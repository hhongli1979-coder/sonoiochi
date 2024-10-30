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
constexpr uint64_t kInputOutputSize = 2;
constexpr uint64_t kBufferNum = 2;
constexpr uint64_t kMaxBlockLen = 65535;
constexpr uint64_t kMaxBlockCount = 4095;
constexpr uint64_t kBlockByteSize = 32;
constexpr uint64_t kMaxDataCopySize = kMaxBlockCount * kMaxBlockLen * kBlockByteSize;

struct CopyParameters {
  uint64_t loop_count_;
  uint64_t copy_len_;
  uint64_t copy_count_;
  uint64_t tail_copy_size_;
  uint64_t tail_copy_len_;
  uint64_t tail_copy_count_;
};

std::pair<uint64_t, uint64_t> GetBlockLenAndCount(uint64_t block_num, uint64_t max_block_len = kMaxBlockLen) {
  // Factorization.
  std::queue<uint64_t> factors;
  uint64_t i = 2;
  while (i * i < block_num) {
    if (block_num % i == 0) {
      block_num /= i;
      factors.push(i);
    } else {
      i += 1;
    }
  }
  if (block_num > 1) {
    factors.push(block_num);
  }

  // Accumulate the factors into block_count or block_len.
  uint64_t block_len = 1;
  while (!factors.empty()) {
    if (block_len * factors.front() <= max_block_len) {
      block_len *= factors.front();
      factors.pop();
    } else {
      break;
    }
  }
  uint64_t block_count = block_num / block_len;
  return {block_len, block_count};
}

CopyParameters GetCopyParameters(uint64_t data_block_num, uint64_t buffer_block_num) {
  CopyParameters copy_parameters;
  copy_parameters.loop_count_ = data_block_num / buffer_block_num;
  std::tie(copy_parameters.copy_len_, copy_parameters.copy_count_) = GetBlockLenAndCount(buffer_block_num);
  copy_parameters.tail_copy_size_ = data_block_num % buffer_block_num;
  std::tie(copy_parameters.tail_copy_len_, copy_parameters.tail_copy_count_) = GetBlockLenAndCount(
    copy_parameters.tail_copy_size_);
  return copy_parameters;
}
} // namespace

namespace optiling {
static ge::graphStatus TilingFunc(gert::TilingContext *context) {
  const auto input = context->GetInputTensor(kIndex0);
  const auto input_num = input->GetShapeSize();
  const auto dtype = input->GetDataType();
  const auto type_size = ge::GetSizeByDataType(dtype);
  const auto input_length = type_size * input_num;
  const auto input_length_algin_block = (((input_length + kBlockByteSize - 1) / kBlockByteSize) * kBlockByteSize);

  const auto platform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
  auto core_num = platform.GetCoreNum();
  uint64_t ub_size = 0;
  platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ub_size);
  const uint64_t buffer_size = ub_size / kBlockByteSize / kInputOutputSize / kBufferNum;

  const auto input_block_num = input_length_algin_block / kBlockByteSize;
  core_num = (core_num < input_block_num) ? core_num : input_block_num;
  // Block number need to copy by each core
  const auto small_core_block_num = input_block_num / core_num;
  // Some big cores need handle the block number remainder.
  const auto big_core_num = input_block_num % core_num;
  // Every big core handle one more block.
  const auto big_core_block_num = small_core_block_num + 1;

  CopyParameters small_copy_parameter = GetCopyParameters(small_core_block_num, buffer_size);
  CopyParameters big_copy_parameter = GetCopyParameters(big_core_block_num, buffer_size);

  MoveToTilingData tiling;
  tiling.set_core_num(core_num);
  tiling.set_buffer_num(kBufferNum);
  tiling.set_buffer_size(buffer_size * kBlockByteSize);
  tiling.set_big_core_num(big_core_num);
  tiling.set_big_core_loop_count(big_copy_parameter.loop_count_);
  tiling.set_big_core_copy_len(big_copy_parameter.copy_len_);
  tiling.set_big_core_copy_count(big_copy_parameter.copy_count_);
  tiling.set_big_core_tail_copy_size(big_copy_parameter.tail_copy_size_);
  tiling.set_big_core_tail_copy_len(big_copy_parameter.tail_copy_len_);
  tiling.set_big_core_tail_copy_count(big_copy_parameter.tail_copy_count_);
  tiling.set_small_core_loop_count(small_copy_parameter.loop_count_);
  tiling.set_small_core_copy_len(small_copy_parameter.copy_len_);
  tiling.set_small_core_copy_count(small_copy_parameter.copy_count_);
  tiling.set_small_core_tail_copy_size(small_copy_parameter.tail_copy_size_);
  tiling.set_small_core_tail_copy_len(small_copy_parameter.tail_copy_len_);
  tiling.set_small_core_tail_copy_count(small_copy_parameter.tail_copy_count_);
  tiling.set_small_core_block_num(small_core_block_num);
  tiling.SaveToBuffer(context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity());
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

  const auto dtype = op.GetInputDesc(kIndex0).GetDataType();
  const auto type_size = ge::GetSizeByDataType(dtype);
  const auto input_length = type_size * input_num;
  if (input_length % kBlockByteSize != 0) {
    resultStr = R"({"ret_code": "1", "reason": "input length can not divide by 32 bytes without remainder."})";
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
  explicit MoveTo(const char *name)
    : OpDef(name) {
    this->Input("from")
        .ParamType(REQUIRED)
        .DataType({ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_INT8, ge::DT_INT16, ge::DT_INT32, ge::DT_UINT8, ge::DT_UINT16,
                   ge::DT_BF16})
        .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND,
                 ge::FORMAT_ND,
                 ge::FORMAT_ND})
        .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND,
                             ge::FORMAT_ND, ge::FORMAT_ND});
    this->Output("to")
        .ParamType(REQUIRED)
        .DataType({ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_INT8, ge::DT_INT16, ge::DT_INT32, ge::DT_UINT8, ge::DT_UINT16,
                   ge::DT_BF16})
        .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND,
                 ge::FORMAT_ND,
                 ge::FORMAT_ND})
        .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND,
                             ge::FORMAT_ND, ge::FORMAT_ND});

    this->SetInferShape(ge::InferShape);
    this->SetInferDataType(ge::InferDataType);

    this->AICore()
        .SetTiling(optiling::TilingFunc)
        .AddConfig("ascend910")
        .AddConfig("ascend910b")
        .AddConfig("ascend310p")
        .AddConfig("ascend910c")
        .SetCheckSupport(optiling::CheckSupported);
  }
};

OP_ADD(MoveTo);
} // namespace ops