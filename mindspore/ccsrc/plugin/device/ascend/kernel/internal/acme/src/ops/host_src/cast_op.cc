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

#include "acme/src/ops/host_src/cast_op.h"

#include <sstream>
#include "utils/log/log.h"
#include "acme/src/core/platform/platform_configs.h"
#include "acme/src/utils/comm_utils.h"
#include "cast/kernel/cast_kernel.h"

using namespace mindspore::internal;

namespace mindspore {
namespace acme {
#define CAST_TAIL_ROUND 64
int32_t CastOp::GetCastDType() {
  auto in_dtype = inputs_[0].GetDtype();
  auto out_dtype = outputs_[0].GetDtype();

  switch (in_dtype) {
    case kTypeFloat16:
      switch (out_dtype) {
        case kTypeFloat32:
          return CastDType::FLOAT16_TO_FLOAT;
        case kTypeBF16:
          return CastDType::FLOAT16_TO_BF16;
        case kTypeInt8:
          return CastDType::FLOAT16_TO_INT8;
        default:
          break;
      }
      break;
    case kTypeFloat32:
      switch (out_dtype) {
        case kTypeFloat16:
          return CastDType::FLOAT_TO_FLOAT16;
        case kTypeBF16:
          return CastDType::FLOAT_TO_BF16;
        default:
          break;
      }
      break;
    case kTypeInt32:
      switch (out_dtype) {
        case kTypeInt64:
          return CastDType::INT32_TO_INT64;
        case kTypeFloat32:
          return CastDType::INT32_TO_FLOAT;
        default:
          break;
      }
      break;
    case kTypeInt64:
      switch (out_dtype) {
        case kTypeInt32:
          return CastDType::INT64_TO_INT32;
        case kTypeFloat32:
          return CastDType::INT64_TO_FLOAT;
        default:
          break;
      }
      break;
    case kTypeBF16:
      switch (out_dtype) {
        case kTypeFloat16:
          return CastDType::BF16_TO_FLOAT16;
        case kTypeFloat32:
          return CastDType::BF16_TO_FLOAT;
        default:
          break;
      }
      break;
    case kTypeInt8:
    case kTypeBool:
      switch (out_dtype) {
        case kTypeFloat16:
          return CastDType::INT8_TO_FLOAT16;
        case kTypeFloat32:
          return CastDType::INT8_TO_FLOAT;
        case kTypeBF16:
          return CastDType::INT8_TO_BF16;
        default:
          break;
      }
      break;
    default:
      break;
  }
  return UNSUPPORTED_DTYPE;
}

uint32_t CastOp::GetMaxUbCount(uint32_t cast_type) {
  auto in_dtype = inputs_[0].GetDtype();
  auto out_dtype = outputs_[0].GetDtype();
  uint32_t cast_dsize = GetTypeSize(in_dtype) + GetTypeSize(out_dtype);

  if (cast_type == CastDType::FLOAT16_TO_BF16 || cast_type == CastDType::BF16_TO_FLOAT16) {
    cast_dsize = cast_dsize + GetTypeSize(kTypeFloat32);
  }

  if (cast_type == CastDType::INT8_TO_FLOAT) {
    cast_dsize = cast_dsize + GetTypeSize(kTypeFloat16);
  }

  if (cast_type == CastDType::INT8_TO_BF16) {
    cast_dsize = cast_dsize + GetTypeSize(kTypeFloat16) + GetTypeSize(kTypeFloat32);
  }

  uint32_t ub_buffer = PlatformConfigs::GetInstance().GetUbSize() - 80;  // tiling
  uint32_t ub_count = ub_buffer / cast_dsize / 2;
  return ub_count;
}

AcmeStatus CastOp::InitImpl() {
  tiling_size_ = sizeof(CastTilingData);
  cast_type_ = GetCastDType();
  if (cast_type_ == UNSUPPORTED_DTYPE) {
    MSOP_LOG(ERROR) << "Unsupported cast from dtype[" << inputs_[0].GetDtype() << "] to dtype["
                    << outputs_[0].GetDtype() << "].";
    return kAcmeError;
  }
  return kAcmeOk;
}

void CastOp::DoUbTiling(uint32_t factor, uint32_t total_num, uint32_t &ub_num, uint32_t &ub_loop, uint32_t &ub_tail) {
  uint32_t aligned_ub_factor = 128;
  ub_loop = CeilDiv(total_num, factor);
  uint32_t ub_tmp_count = CeilDiv(total_num, ub_loop);
  ub_num = (ub_tmp_count + aligned_ub_factor - 1) / aligned_ub_factor * aligned_ub_factor;
  if (ub_num > factor) {
    ub_num = ub_tmp_count / aligned_ub_factor * aligned_ub_factor;
  }
  ub_loop = CeilDiv(total_num, ub_num);
  ub_tail = total_num - (ub_loop - 1) * ub_num;
  ub_tail = UpRound(ub_tail, CAST_TAIL_ROUND);
}

AcmeStatus CastOp::TilingImpl(RawHostAddr host_ptr, HostRunInfoPtr *run_info_ptr) {
  CastTilingData *tiling = (CastTilingData *)host_ptr;
  tiling->cast_dtype = cast_type_;

  tiling->core_num = PlatformConfigs::GetInstance().GetCoreNum() * 2;
  tiling->buffer_num = 1;

  tiling->avg_block_count = 0;
  tiling->avg_block_ub_num = 0;
  tiling->avg_block_ub_tail = 0;
  tiling->avg_block_ub_loop = 0;

  tiling->tail_block_count = 0;
  tiling->tail_block_ub_num = 0;
  tiling->tail_block_ub_tail = 0;
  tiling->tail_block_ub_loop = 0;

  const uint32_t multi_core_threshold = 32 * 2;  // CAST_MAXOUT_DTYPENUM * DOUBLE_BUFFER_SIZE
  uint32_t total_num = inputs_[0].ElementNum();
  bool need_multi_core = total_num > multi_core_threshold;

  if (need_multi_core) {
    /* core count */
    uint32_t aligned_block_factor = 128;
    tiling->avg_block_count = CeilDiv(total_num, tiling->core_num);
    tiling->avg_block_count = UpRound(tiling->avg_block_count, aligned_block_factor);
    tiling->core_num = CeilDiv(total_num, tiling->avg_block_count);
    tiling->tail_block_count = total_num - (tiling->core_num - 1) * tiling->avg_block_count;

    /* buffer num */
    uint32_t factor = GetMaxUbCount(tiling->cast_dtype);  // MAX_DTYPE int64 hast 88
    bool need_double_buffer = tiling->avg_block_count > factor;

    /* avg core ub count */
    DoUbTiling(factor, tiling->avg_block_count, tiling->avg_block_ub_num, tiling->avg_block_ub_loop,
               tiling->avg_block_ub_tail);

    /* tail core ub count */
    DoUbTiling(factor, tiling->tail_block_count, tiling->tail_block_ub_num, tiling->tail_block_ub_loop,
               tiling->tail_block_ub_tail);
  } else {
    tiling->core_num = 1;
    tiling->tail_block_count = total_num;
    tiling->tail_block_ub_num = UpRound(total_num, CAST_TAIL_ROUND);
    tiling->tail_block_ub_tail = UpRound(total_num, CAST_TAIL_ROUND);
    tiling->tail_block_ub_loop = 1;
  }

  HostRunInfoComm run_info_comm;
  run_info_comm.block_dims_ = tiling->core_num;
  run_info_comm.any_value0_ = static_cast<uint64_t>(tiling->cast_dtype);
  SetHostRunInfoComm(run_info_comm, run_info_ptr);
  return kAcmeOk;
}

std::string CastOp::DumpTiling(const RawHostAddr host_ptr) const {
  std::ostringstream ss;
  auto tiling = reinterpret_cast<const CastTilingData *>(host_ptr);
  ss << *tiling;
  return ss.str();
}

ShapeInfoList CastOp::InferShape(const ShapeInfoList &inputs_shape) const {
  return inputs_shape;
}

AcmeStatus CastOp::LaunchImpl(const InputsAddrList &input_ptrs, const OutputsAddrList &output_ptrs,
                              const WsAddrList &ws_ptrs, void *stream) {
  auto cast_type = static_cast<uint32_t>(host_run_info_comm_ptr_->any_value0_);
  cast_do(host_run_info_comm_ptr_->block_dims_, nullptr, stream, static_cast<uint8_t *>(input_ptrs[0]),
          static_cast<uint8_t *>(output_ptrs[0]), static_cast<uint8_t *>(tiling_device_addr_), cast_type);
  return kAcmeOk;
}
}  // namespace acme
}  // namespace mindspore
