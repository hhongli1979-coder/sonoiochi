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

#include "ops/quant_dtype_cast.h"
#include "utils/check_convert_utils.h"
#include "ops/op_utils.h"
#include "abstract/ops/primitive_infer_map.h"
#include "mindapi/src/helper.h"

namespace mindspore {
namespace ops {
namespace {
constexpr size_t kTableExtend = 3;
constexpr int kAlignOffset = 7;
abstract::ShapePtr QuantDTypeCastInferShape(const PrimitivePtr &primitive,
                                            const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  auto prim_name = primitive->name();
  const int64_t kInputNum = 1;
  CheckAndConvertUtils::CheckInputArgs(input_args, kGreaterEqual, kInputNum, prim_name);
  auto x = input_args[0]->BuildShape();
  (void)CheckAndConvertUtils::CheckArgs<abstract::AbstractTensor>(prim_name, input_args, 0);
  auto shape_element = x->cast<abstract::ShapePtr>();
  MS_EXCEPTION_IF_NULL(shape_element);
  return shape_element;
}

TypePtr QuantDTypeCastInferType(const PrimitivePtr &prim, const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(prim);
  auto prim_name = prim->name();
  const int64_t kInputNum = 1;
  CheckAndConvertUtils::CheckInputArgs(input_args, kGreaterEqual, kInputNum, prim_name);
  MS_EXCEPTION_IF_NULL(input_args[0]);
  auto x_type = input_args[0]->BuildType();
  const std::set<TypePtr> valid_types = {kInt8, kFloat32};
  (void)CheckAndConvertUtils::CheckTensorTypeValid("input_x", x_type, valid_types, prim_name);
  auto type_ptr = mindspore::TypeIdToType(kNumberTypeFloat32);
  return type_ptr;
}

size_t CountBits(int32_t x) {
  constexpr size_t kInt32Mask = 31;
#ifdef _MSC_VER
  int num = 0;
  uint32_t tmp = x;
  tmp |= 1;
  while (!(tmp & INT32_MIN)) {
    num += 1;
    tmp <<= 1;
  }
  return num ^ kInt32Mask;
#else
  return __builtin_clz(x) ^ kInt32Mask;
#endif
}

void FSECreateStatesForDecoding(const uint32_t *symbol_frequency, int symbol_frequency_count, size_t table_log,
                                uint16_t *new_state_baseline, uint8_t *bit_count, uint16_t *symbol_table) {
  MS_EXCEPTION_IF_NULL(symbol_frequency);
  MS_EXCEPTION_IF_NULL(new_state_baseline);
  MS_EXCEPTION_IF_NULL(bit_count);
  MS_EXCEPTION_IF_NULL(symbol_table);
  const size_t table_size = 1u << table_log;
  const size_t table_mask = table_size - 1;
  size_t step = ((table_size >> 1u) + (table_size >> kTableExtend) + kTableExtend);
  size_t pos = 0;
  for (int sym = 0; sym < symbol_frequency_count; sym++) {
    for (uint32_t i = 0; i < symbol_frequency[sym]; i++) {
      symbol_table[pos] = sym;
      pos = (pos + step) & table_mask;
      while (pos > table_mask) {
        pos = (pos + step) & table_mask;
      }
    }
  }
  MS_EXCEPTION_IF_CHECK_FAIL(pos == 0, "pos must equal 0");

  // defensive copy to not mutate frequency:
  std::vector<uint32_t> frequency(symbol_frequency, symbol_frequency + symbol_frequency_count);

  for (size_t i = 0; i < table_size; i++) {
    uint16_t sym = symbol_table[i];
    uint32_t x = frequency[sym];
    frequency[sym] += 1;
    MS_EXCEPTION_IF_CHECK_FAIL(table_log >= CountBits(x), "table_log must large CountBits(x)");
    bit_count[i] = static_cast<uint8_t>(table_log - CountBits(x));
    new_state_baseline[i] = (x << bit_count[i]) - table_size;
  }
}

void DeserializeData(int8_t *data8, size_t data_size) {
  MS_EXCEPTION_IF_NULL(data8);

  size_t i = 0;
  int32_t curr_chunk_index = -1;  // the index of the next chunk that we will write to
  uint64_t curr_chunk = 0;
  int8_t curr_bit_count = 0;  // the number of bits that are currently written in the register.
  // 16bit for frequency_count
  uint16_t frequency_count = *(reinterpret_cast<uint16_t *>(&data8[i]));
  i += sizeof(uint16_t);
  MS_EXCEPTION_IF_CHECK_FAIL(i < data_size, "index out range");

  // 16bit for table_log
  size_t table_log_ = *(reinterpret_cast<uint16_t *>(&data8[i]));
  i += sizeof(uint16_t);
  MS_EXCEPTION_IF_CHECK_FAIL(i < data_size, "index out range");

  // 32bit for ChunkCount
  auto chunk_count_ = *(reinterpret_cast<uint32_t *>(&data8[i]));
  const size_t offset = 2u;
  // 32bit for CurrChunkIndex
  curr_chunk_index = chunk_count_ - offset;
  i += sizeof(uint32_t);
  MS_EXCEPTION_IF_CHECK_FAIL(i < data_size, "index out range");
  // 32bit * frequency_count for frequency
  auto frequency = reinterpret_cast<uint32_t *>(&data8[i]);
  i += frequency_count * sizeof(uint32_t);
  // Used for 8-byte(64bit) alignment
  i = ((i + kAlignOffset) >> kTableExtend) << kTableExtend;
  MS_EXCEPTION_IF_CHECK_FAIL(i < data_size, "index out range");
  // 32bit * frequency_count for centroids
  auto centroids_ = reinterpret_cast<void *>(&data8[i]);
  size_t centroids_size_ = frequency_count * sizeof(float);
  i += centroids_size_;
  // Used for 8-byte(64bit) alignment
  i = ((i + kAlignOffset) >> kTableExtend) << kTableExtend;
  MS_EXCEPTION_IF_CHECK_FAIL(i < data_size, "index out range");
  // 64bit * GetCurrChunkIndex() + 1 for Chunks.
  uint64_t *chunks_ = reinterpret_cast<uint64_t *>(&data8[i]);
  size_t chunk_size_ = (curr_chunk_index + 1) * sizeof(uint64_t);
  i += chunk_size_;
  MS_EXCEPTION_IF_CHECK_FAIL(i < data_size, "index out range");
  // 64bit for CurrChunk
  curr_chunk = *(reinterpret_cast<uint64_t *>(&data8[i]));
  i += sizeof(uint64_t);
  MS_EXCEPTION_IF_CHECK_FAIL(i < data_size, "index out range");
  // 8bit for CurrBitCount
  curr_bit_count = *(reinterpret_cast<uint8_t *>(&data8[i]));

  size_t table_size_ = 1u << table_log_;
  uint16_t *states_table_ = static_cast<uint16_t *>(malloc(table_size_ * sizeof(uint16_t)));
  MS_EXCEPTION_IF_NULL(states_table_);
  uint8_t *bit_count_table_ = static_cast<uint8_t *>(malloc(table_size_ * sizeof(uint8_t)));
  MS_EXCEPTION_IF_NULL(bit_count_table_);
  uint16_t *symbol_table_ = static_cast<uint16_t *>(malloc(table_size_ * sizeof(uint16_t)));
  MS_EXCEPTION_IF_NULL(symbol_table_);

  FSECreateStatesForDecoding(frequency, frequency_count, table_log_, states_table_, bit_count_table_, symbol_table_);

  MS_LOG(ERROR) << "curr_chunk_index:" << curr_chunk_index;
  MS_LOG(ERROR) << "curr_chunk:" << curr_chunk;
  MS_LOG(ERROR) << "curr_bit_count:" << curr_bit_count;

  MS_LOG(ERROR) << "table_log_:" << table_log_;
  MS_LOG(ERROR) << "states_table_:" << states_table_;
  MS_LOG(ERROR) << "bit_count_table_:" << bit_count_table_;
  MS_LOG(ERROR) << "symbol_table_:" << symbol_table_;

  MS_LOG(ERROR) << "chunks_:" << chunks_;
  MS_LOG(ERROR) << "chunk_count_:" << chunk_count_;

  MS_LOG(ERROR) << "centroids_size_:" << centroids_size_;
  MS_LOG(ERROR) << "centroids_:" << centroids_;
}

void Deserialize(const AbstractBasePtr &data) {
  if (data->isa<abstract::AbstractTensor>()) {
    auto data_ptr = data->cast<abstract::AbstractTensorPtr>();
    MS_EXCEPTION_IF_NULL(data_ptr);
    auto data_value_ptr = data_ptr->BuildValue();
    MS_EXCEPTION_IF_NULL(data_value_ptr);
    auto data_tensor = data_value_ptr->cast<tensor::TensorPtr>();
    if (data_tensor == nullptr || data_tensor->ElementsNum() == 0) {
      return;
    }
    DeserializeData(static_cast<int8_t *>(data_tensor->data_c()), data_tensor->Size());
  }
}
}  // namespace

MIND_API_OPERATOR_IMPL(QuantDTypeCast, BaseOperator);
void QuantDTypeCast::set_src_t(const int64_t src_t) { (void)AddAttr(kSrcT, api::MakeValue(src_t)); }
int64_t QuantDTypeCast::get_src_t() const {
  auto value_ptr = this->GetAttr(kSrcT);
  return GetValue<int64_t>(value_ptr);
}
void QuantDTypeCast::set_dst_t(const int64_t dst_t) { (void)AddAttr(kDstT, api::MakeValue(dst_t)); }
int64_t QuantDTypeCast::get_dst_t() const { return GetValue<int64_t>(GetAttr(kDstT)); }
void QuantDTypeCast::set_axis(const int64_t axis) { (void)AddAttr(kAxis, api::MakeValue(axis)); }
int64_t QuantDTypeCast::get_axis() const { return GetValue<int64_t>(GetAttr(kAxis)); }

void QuantDTypeCast::Init(const int64_t src_t, const int64_t dst_t) {
  this->set_src_t(src_t);
  this->set_dst_t(dst_t);
}

AbstractBasePtr QuantDTypeCastInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                                    const std::vector<AbstractBasePtr> &input_args) {
  auto infer_type = QuantDTypeCastInferType(primitive, input_args);
  auto infer_shape = QuantDTypeCastInferShape(primitive, input_args);
  const auto &data = input_args[kInputIndex0];
  Deserialize(data);
  return abstract::MakeAbstract(infer_shape, infer_type);
}

REGISTER_PRIMITIVE_EVAL_IMPL(QuantDTypeCast, prim::kPrimQuantDTypeCast, QuantDTypeCastInfer, nullptr, true);
}  // namespace ops
}  // namespace mindspore
