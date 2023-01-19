/**
 * Copyright 2023 Huawei Technologies Co., Ltd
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

#include <unordered_map>
#include <vector>
#include <memory>
#include "src/litert/convert_pack_info.h"
#include "nnacl/op_base.h"
#include "src/litert/kernel/cpu/int8/matmul_dynamic_base_int8.h"

namespace mindspore {
namespace {
using UnpackFunc = void (*)(void *, void *, int, int);

void RowMajor2Col4x16MajorInt8Unpack(void *src, void *dst, int row, int col) {
  int row_4 = UP_ROUND(row, C4NUM);
  int stride = C16NUM * C4NUM;
  auto src_int8 = static_cast<int8_t *>(src);
  auto dst_int8 = static_cast<int8_t *>(dst);
  for (int r = 0; r < row_4; ++r) {
    for (int c = 0; c < col; ++c) {
      int stride_idx = c / C16NUM * (row_4 / C4NUM) + r / C4NUM;
      if (r >= row) {
        continue;
      } else {
        int src_idx = r * col + c;
        src_int8[src_idx] = dst_int8[stride * stride_idx + c % C16NUM * C4NUM + r % C4NUM];
      }
    }
  }
}

std::unordered_map<std::string, UnpackFunc> unpack_func_map = {
  {"RowMajor2Col4x16MajorInt8Unpack", RowMajor2Col4x16MajorInt8Unpack},
};
}  // namespace

namespace {
std::unordered_map<TypeId, std::string> type_string_map = {
  {kNumberTypeInt8, "Int8"},
  {kNumberTypeFloat32, "Fp32"},
};
// temp pack info, information from flatbuffer in later version.
class PackInfo {
 public:
  int colTile() { return 0; }
  int deepTile() { return 0; }
  int colAlign() { return 0; }
  int deepAlign() { return 0; }
  int bBatch() { return 0; }
  std::vector<int> *weightBiasSum() { return nullptr; }
};

std::string GetUnpackFuncName(bool transpose_b, int deep_tile, int col_tile, TypeId data_type) {
  std::string result = "RowMajor2";
  result += transpose_b ? "Row" : "Col";
  result += std::to_string(deep_tile) + "x";
  result += std::to_string(col_tile) + "Major";
  result += (type_string_map.find(data_type) != type_string_map.end()) ? type_string_map[data_type] : "";
  result += "Unpack";
  return result;
}
int ConvertMatmulPackInfo(kernel::KernelExec *kernel_exec, const schema::Tensor *tensor, const std::string &backend) {
  MS_CHECK_TRUE_MSG(kernel_exec->in_tensors().size() >= kInputSize1, lite::RET_ERROR,
                    "kernel doesn't have weight tensor.");
  MS_CHECK_TRUE_MSG(tensor != nullptr, lite::RET_NULL_PTR, "tensor is nullptr.");
  auto dst_tensor = kernel_exec->in_tensors()[SECOND_INPUT];
  auto pack_info = std::make_unique<PackInfo>();
  MS_CHECK_TRUE_MSG(pack_info != nullptr, lite::RET_NULL_PTR, "pack info is nullptr.");
  bool need_unpack = false;
  auto kernel = kernel_exec->kernel();
  MS_CHECK_TRUE_MSG(kernel != nullptr, lite::RET_NULL_PTR, "kernel is nullptr.");
  auto param = reinterpret_cast<MatMulParameter *>(kernel_exec->op_parameter());
  if (dst_tensor->data_type() == kNumberTypeInt8) {
    if (kernel->quant_type() == schema::QuantType_QUANT_ALL) {
      if (param->matmul_type_ != kMatmulInt8Cpu) {
        need_unpack = true;
      }
    } else if (kernel->quant_type() == schema::QuantType_QUANT_DYNAMIC) {
      if (param->matmul_type_ != kMatmulDynamicSdotInt8Cpu && backend == "ANDROID_ARM_CPU") {
        need_unpack = true;
      } else {
        auto matmul_kernel = static_cast<kernel::MatmulDynamicBaseInt8CPUKernel *>(kernel);
        MS_CHECK_TRUE_MSG(pack_info->weightBiasSum() != nullptr, lite::RET_NULL_PTR,
                          "pack info weight sum is nullptr.");
        matmul_kernel->SetWeightIsPacked(true);
        matmul_kernel->SetWeightSumsFromModel(const_cast<int *>(pack_info->weightBiasSum()->data()));
      }
    }
  }

  if (need_unpack) {
    std::string unpack_name =
      GetUnpackFuncName(param->b_transpose_, pack_info->deepTile(), pack_info->colTile(), dst_tensor->data_type());
    if (unpack_func_map.find(unpack_name) == unpack_func_map.end()) {
      MS_LOG(ERROR) << "unpack func is undefinded.";
      return lite::RET_ERROR;
    }
    auto unpack_func = unpack_func_map[unpack_name];
    void *unpack_data = malloc(dst_tensor->Size());
    if (unpack_data == nullptr) {
      MS_LOG(ERROR) << "malloc unpack data failed.";
      return lite::RET_NULL_PTR;
    }
    auto w_shape = dst_tensor->shape();
    MS_ASSERT(w_shape.szie() >= DIMENSION_2D);
    auto col = w_shape[w_shape.size() - 1];
    auto deep = w_shape[w_shape.size() - 2];
    void *pack_b_ptr = dst_tensor->data();
    for (int i = 0; i < pack_info->bBatch(); i++) {
      void *current_weight;
      void *current_b_pack;
      if (dst_tensor->data_type() == kNumberTypeInt8) {
        current_weight = static_cast<void *>(static_cast<int8_t *>(unpack_data) + i * deep * col);
        current_b_pack =
          static_cast<void *>(static_cast<int8_t *>(pack_b_ptr) + i * pack_info->colAlign() * pack_info->deepAlign());
      } else {
        free(unpack_data);
        MS_LOG(ERROR) << "unsupported data type.";
        return lite::RET_ERROR;
      }
      unpack_func(current_weight, current_b_pack, deep, col);
    }
    memcpy(dst_tensor->MutableData(), unpack_data, dst_tensor->Size());
    free(unpack_data);
  }
  return lite::RET_OK;
}
}  // namespace

namespace lite {
int ConvertPackInfo(kernel::KernelExec *kernel_exec, const schema::Tensor *tensor, const std::string &backend) {
  if (kernel_exec->type() == schema::PrimitiveType_MatMulFusion) {
    return ConvertMatmulPackInfo(kernel_exec, tensor, backend);
  }
  return RET_OK;
}
}  // namespace lite
}  // namespace mindspore
