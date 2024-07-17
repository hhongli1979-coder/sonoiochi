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

#include "acme/src/ops/host_src/matmul_op.h"

#include <string.h>
#include <bitset>
#include "acme/src/utils/asd_utils.h"
#include "acme/src/core/platform/rt_funcs.h"
#include "acme/src/core/platform/platform_configs.h"
#include "matmul_common/tiling_utils.h"
#include "utils/register/kernel_registry.h"

namespace mindspore {
namespace acme {
MatmulOp::MatmulOp(const InputsImmutableInfoList &inputs_ii, const OutputsImmutableInfoList &outputs_ii,
                   const MatmulParam &param)
    : AcmeOp(inputs_ii, outputs_ii), param_(param) {}

void MatmulOp::SetFusionLevel() {
  if (param_.with_bias) {
    fusion_level_ = MatMulFusionLevel::CUBE;
  } else if(param_.with_relu || param_.with_gelu || param_.with_bias_fastgelu) {
    fusion_level_ = MatMulFusionLevel::MIX;
  } else {
    fusion_level_ = MatMulFusionLevel::NONE;
  }
}

AcmeStatus MatmulOp::InitImpl() {
  auto soc_name = RtFuncs::GetInstance().GetSocVersion();
  if (soc_name.find("Ascend910B") == std::string::npos) {
    MSOP_LOG(ERROR) << "matmul impl cannot support in this soc, soc is " << soc_name;
    return kAcmeError;
  }
  if (soc_name == "Ascend910B2" || soc_name == "Ascend910B2C" || soc_name == "Ascend910B1") {
    tuning_table_ = tlmTuneConfig910B2;
    tuning_table_custom_ = MatMulTuneConfig910B2;
  } else {
    tuning_table_ = tlmTuneConfig910B4;
    tuning_table_custom_ = MatMulTuneConfig910B4;
  }

  SetFusionLevel();

  tiling_size_ = maxTilingBufSize;

  // if TilingFunc use PlatformConfigs directly, these could be deleted.
  hw_info_.l0aSize = PlatformConfigs::GetInstance().GetL0aSize();
  hw_info_.l0bSize = PlatformConfigs::GetInstance().GetL0bSize();
  hw_info_.l0cSize = PlatformConfigs::GetInstance().GetL0cSize();
  hw_info_.coreNum = PlatformConfigs::GetInstance().GetCoreNum();
  hw_info_.l2Size = PlatformConfigs::GetInstance().GetL2Size();
  hw_info_.l1Size = PlatformConfigs::GetInstance().GetL1Size();
  hw_info_.ubSize = PlatformConfigs::GetInstance().GetUbSize();
  return kAcmeOk;
}

bool MatmulOp::UseCustomMatMul() {
  if (!param_.transpose_a && param_.transpose_b && RtFuncs::GetInstance().GetSocVersion() == "Ascend910B4") {
    if (m_ <= 16 && n_ == 8192) {
      return true;
    }
  }
  return false;
}


bool MatmulOp::GenTilingId(uint32_t &tiling_id) {
  /*
  tiling id rules:
    12~15 (4bytes): fusion_type
    8~11 (4bytes): out_dtype
    4~7 (4bytes): in_dtype
    0~3 (4bytes): algorithm
  */

  uint32_t fusion_type = 0;
  if (param_.with_relu) {
    fusion_type = 1;
  } else if (param_.with_gelu) {
    fusion_type = 2;
  } else if (param_.with_bias) {
    fusion_type = 3;
  } else if (param_.with_bias_fastgelu) {
    fusion_type = 4;
  }

  uint32_t in_dtype = 0;
  uint32_t enable_dequant = 0;
  if (inputs_[0].GetDtype() == kTypeFloat16) {
    in_dtype = 0;
  } else if (inputs_[0].GetDtype() == kTypeBF16) {
    in_dtype = 1;
  } else if (inputs_[0].GetDtype() == kTypeInt8) {
    in_dtype = 2;
    enable_dequant = 1;
  } else {
    MSOP_LOG(ERROR) << "Tiling error: invalid input dtype = " << inputs_[0].GetDtype();
    return false;
  }

  uint32_t out_dtype = 0;
  if (outputs_[0].GetDtype() == kTypeFloat16) {
    out_dtype = 0;
  } else if (outputs_[0].GetDtype() == kTypeBF16) {
    out_dtype = 1;
  } else {
    MSOP_LOG(ERROR) << "Tiling error: invalid output dtype = " << outputs_[0].GetDtype();
    return false;
  }

  tiling_id = (tiling_id << 4) + (uint32_t)enable_dequant;
  tiling_id = (tiling_id << 4) + (uint32_t)fusion_type;
  tiling_id = (tiling_id << 4) + (uint32_t)out_dtype;
  tiling_id = (tiling_id << 4) + (uint32_t)in_dtype;
  tiling_id = (tiling_id << 4) + (uint32_t)algo_;

  return true;
}

void MatmulOp::GetTunedKey() {
  // 特殊场景：如果m足够小，不占用block_idx方向切分，都可以整切处理。默认都用-1处理。
  tune_key_ = {static_cast<int>(m_),
               static_cast<int>(k_),
               static_cast<int>(n_),
               static_cast<int>(0),
               static_cast<int>(0),
               param_.transpose_a,
               param_.transpose_b,
               static_cast<int>(inputs_[0].GetDtype()),
               static_cast<int>(outputs_[0].GetDtype())};
}

AcmeStatus MatmulOp::TilingImpl(RawHostAddr host_ptr, HostRunInfoPtr *run_info_ptr) {
  m_ = (!param_.transpose_a) ? inputs_[0].GetShape()[0] : inputs_[0].GetShape()[1];
  k_ = (!param_.transpose_a) ? inputs_[0].GetShape()[1] : inputs_[0].GetShape()[0];
  n_ = (!param_.transpose_b) ? inputs_[1].GetShape()[1] : inputs_[1].GetShape()[0];

  const char *flag = std::getenv("USE_LLM_CUSTOM_MATMUL");
  if ((flag && std::string(flag) == "on") || (!flag && UseCustomMatMul())) {
    algo_ = MatMulAlgo::LLM_CUSTOM;
  } else {
    algo_ = MatMulAlgo::PP;
  }

  uint32_t tiling_id = 0;
  bool valid_flag = GenTilingId(tiling_id);

  if (!valid_flag) {
    return kAcmeError;
  }

  GetTunedKey();
  uint32_t block_dim = 0;
  PpTilingData tilingdata;
  TilingBasicFromPp(block_dim, tilingdata);
  AcmeStatus ret;
  if (algo_ == MatMulAlgo::LLM_CUSTOM) {
    ret = TilingLLMCustom(host_ptr, tiling_id, block_dim, tilingdata);
  } else {
    ret = TilingPp(host_ptr, tiling_id, block_dim, tilingdata);
  }

  if (ret != kAcmeOk) {
    MSOP_LOG(ERROR) << "Matmul tiling failed.";
    return ret;
  }

  HostRunInfoComm run_info;
  run_info.block_dims_ = block_dim;
  run_info.any_value0_ = tiling_id;
  SetHostRunInfoComm(run_info, run_info_ptr);
  return kAcmeOk;
}

AcmeStatus MatmulOp::LaunchMix(const InputsAddrList &input_ptrs, const OutputsAddrList &output_ptrs, void *stream) {
  auto kernel_args = input_ptrs;
  uint8_t input_size = static_cast<uint8_t>(input_ptrs.size());
  while(input_size < 4) {
    (void)kernel_args.push_back(nullptr);
    ++input_size;
  }
  (void)kernel_args.push_back(static_cast<RawDeviceAddr>(output_ptrs[0]));
  (void)kernel_args.push_back(static_cast<RawDeviceAddr>(tiling_device_addr_));

  auto args_size = static_cast<uint32_t>(sizeof(RawDeviceAddr) * kernel_args.size());
  static const std::string name = "matmul_postfusion_func";
  auto ret = RtFuncs::GetInstance().GetRtKernelLaunchFunc()(name.c_str(), host_run_info_comm_ptr_->block_dims_, kernel_args.data(), args_size, nullptr,
                                    stream);
  if (ret != RT_ERROR_NONE) {
    MSOP_LOG(ERROR) << "Call rtKernelLaunch failed. ret: " << ret;
    return kAcmeError;
  }

  return kAcmeOk;
}

AcmeStatus MatmulOp::LaunchImpl(const InputsAddrList &input_ptrs, const OutputsAddrList &output_ptrs,
                                const WsAddrList &ws_ptrs, void *stream) {
  auto fusion_type = static_cast<uint32_t>((host_run_info_comm_ptr_->any_value0_ >> 12)& 0b1111);
  auto enable_dequant = static_cast<uint32_t>((host_run_info_comm_ptr_->any_value0_ >> 16)& 0b1111);
  if (enable_dequant) {
    MatMulOp(host_run_info_comm_ptr_->block_dims_, nullptr, stream, static_cast<uint8_t *>(input_ptrs[0]),
            static_cast<uint8_t *>(input_ptrs[1]), static_cast<uint8_t *>(input_ptrs[2]),
            static_cast<uint8_t *>(input_ptrs[3]), static_cast<uint8_t *>(output_ptrs[0]),
            static_cast<uint8_t *>(tiling_device_addr_));
  } else if (fusion_type == 0) {
    MatMulOp(host_run_info_comm_ptr_->block_dims_, nullptr, stream, static_cast<uint8_t *>(input_ptrs[0]),
             static_cast<uint8_t *>(input_ptrs[1]), nullptr, nullptr, static_cast<uint8_t *>(output_ptrs[0]),
             static_cast<uint8_t *>(tiling_device_addr_));
  } else if (fusion_type == 3) {
    MatMulOp(host_run_info_comm_ptr_->block_dims_, nullptr, stream, static_cast<uint8_t *>(input_ptrs[0]),
            static_cast<uint8_t *>(input_ptrs[1]), static_cast<uint8_t *>(input_ptrs[2]), nullptr,
            static_cast<uint8_t *>(output_ptrs[0]), static_cast<uint8_t *>(tiling_device_addr_));
  } else {
    LaunchMix(input_ptrs, output_ptrs, stream);
  }

  return kAcmeOk;
}

static void GetTunedValue(const std::vector<int> &tuned_config, PpTilingData &tiling_data, uint32_t &block_dim) {
  tiling_data.opShape.m0 = tuned_config[0];
  tiling_data.opShape.n0 = tuned_config[1];
  tiling_data.opShape.k0 = tuned_config[2];
  tiling_data.mLoop = tuned_config[3];
  tiling_data.nLoop = tuned_config[4];
  tiling_data.kLoop = tuned_config[5];
  tiling_data.coreLoop = tuned_config[6];
  block_dim = tuned_config[7];
  tiling_data.swizzlCount = tuned_config[8];
  tiling_data.swizzleDirect = tuned_config[9];
}

bool MatmulOp::GetPpMatmulTiling(const MatMulInfo &mm_info, uint32_t &block_dim,
                                 PpTilingData &tiling_data, const REPO &tuning_table, const std::vector<int> &tune_key) {
  OpShape op_shape;
  op_shape.batchSize = mm_info.batchSize;
  op_shape.m = mm_info.m;
  op_shape.n = mm_info.n;
  op_shape.k = mm_info.k;
  tiling_data.opShape = op_shape;
  tiling_data.SetTilingKey(mm_info, 0, 0);

  if (!DisableRepo()) {
    auto it = tuning_table.find(tune_key);
    if (it != tuning_table.end()) {
      GetTunedValue(it->second, tiling_data, block_dim);
      return true;
    }
  }

  if (op_shape.m < op_shape.n) {
    TilingFunc<false, OpShape, PpTilingData, HardwareInfo, MatMulInfo>(op_shape, tiling_data, hw_info_, mm_info);
  } else {
    TilingFunc<true, OpShape, PpTilingData, HardwareInfo, MatMulInfo>(op_shape, tiling_data, hw_info_, mm_info);
  }

  uint32_t direct = Swizzl<PpTilingData>(tiling_data);
  block_dim = tiling_data.End(mm_info);
  tiling_data.SetTilingKey(mm_info, direct, 0);
  return true;
}

AcmeStatus MatmulOp::TilingPp(RawHostAddr &tiling_addr, uint32_t tiling_id, const uint32_t &block_dim,
                         const PpTilingData &tilingdata) {
  PpMatmulTilingData t_;
  t_.batch = tilingdata.opShape.batchSize;
  t_.m = tilingdata.opShape.m;
  t_.k = tilingdata.opShape.k;
  t_.n = tilingdata.opShape.n;
  t_.m0 = tilingdata.opShape.m0;
  t_.k0 = tilingdata.opShape.k0;
  t_.n0 = tilingdata.opShape.n0;
  t_.mLoop = tilingdata.mLoop;
  t_.kLoop = tilingdata.kLoop;
  t_.nLoop = tilingdata.nLoop;
  t_.coreLoop = tilingdata.coreLoop;
  t_.swizzlCount = tilingdata.swizzlCount;
  t_.tilingKey = tilingdata.tilingKey;
  t_.blockDim = block_dim;
  t_.swizzleDirect = tilingdata.swizzleDirect;
  t_.splitk = 0;
  t_.enShuffleK = getShuffleFlagFromEnv();
  t_.tilingId = tiling_id;
  if (fusion_level_ == MatMulFusionLevel::MIX) {
    void *ffts_addr;
    uint32_t ffts_len;
    auto ret = RtFuncs::GetInstance().GetRtGetC2cCtrlAddrFunc()((uint64_t *)&ffts_addr, &ffts_len);
    if (ret != RT_ERROR_NONE) {
      MSOP_LOG(ERROR) << "FFTS get failed.";
      return kAcmeError;
    }
    t_.sync_addr = (uint64_t)ffts_addr;
  }

  memcpy(tiling_addr, &t_, sizeof(PpMatmulTilingData));
  return kAcmeOk;
}

void MatmulOp::TilingBasicFromPp(uint32_t &block_dim, PpTilingData &tilingdata) {
  static std::unordered_map<DataType, float> kDTypeMap = {{DataType::kTypeInt8, 1.0},
                                                     {DataType::kTypeFloat16, 2.0},
                                                     {DataType::kTypeBF16, 2.0},
                                                     {DataType::kTypeFloat32, 4.0}};
  MatMulInfo mm_info;
  mm_info.batchSize = 1;
  mm_info.m = m_;
  mm_info.k = k_;
  mm_info.n = n_;
  mm_info.transA = param_.transpose_a;
  mm_info.transB = param_.transpose_b;
  mm_info.isInt8 = (inputs_[0].GetDtype() == kTypeInt8);
  mm_info.inDtype = kDTypeMap[inputs_[0].GetDtype()];
  mm_info.outDtype = kDTypeMap[outputs_[0].GetDtype()];
  mm_info.biasFlag = param_.with_bias;
  GetPpMatmulTiling(mm_info, block_dim, tilingdata, tuning_table_, tune_key_);
}

void MatmulOp::SetTunedValueCustom(const std::vector<int> &tuned_config) {
  t_.BlockDimM = tuned_config[0];
  t_.BlockDimN = tuned_config[1];
  t_.BaseM = tuned_config[2];
  t_.BaseK = tuned_config[3];
  t_.BaseN = tuned_config[4];
  t_.MmadM = t_.BaseM;
  t_.MmadK = tuned_config[5];
  t_.MmadN = t_.BaseN;
}

AcmeStatus MatmulOp::TilingLLMCustom(RawHostAddr tiling_addr, uint64_t tiling_id, uint32_t &block_dim,
                                     const PpTilingData &tilingdata) {
  if (fusion_level_ == MatMulFusionLevel::MIX) {
    void *ffts_addr;
    uint32_t ffts_len;
    auto ret = RtFuncs::GetInstance().GetRtGetC2cCtrlAddrFunc()((uint64_t *)&ffts_addr, &ffts_len);
    if (ret != RT_ERROR_NONE) {
      MSOP_LOG(ERROR) << "FFTS get failed.";
      return kAcmeError;
    }

    t_.sync_addr = (uint64_t)ffts_addr;
  }

  t_.shuffleFlag = getShuffleFlagFromEnv();
  t_.TransA = param_.transpose_a;
  t_.TransB = param_.transpose_b;

  bool is_int8 = (inputs_[0].GetDtype() == kTypeInt8);
  uint32_t tilingKey = static_cast<uint32_t>(param_.transpose_a);
  tilingKey = (tilingKey << 1) + static_cast<uint32_t>(param_.transpose_b);
  tilingKey = (tilingKey << 1) + static_cast<uint32_t>(is_int8);
  t_.tilingKey = tilingKey;

  bool has_tuned = false;
  auto it = tuning_table_custom_.find(tune_key_);
  if (it != tuning_table_custom_.end()) {
    SetTunedValueCustom(it->second);
    has_tuned = true;
  }
  if (!has_tuned) {
    t_.BaseM = std::min(m_, tilingdata.opShape.m0);
    t_.BaseN = tilingdata.opShape.n0;
    for (int32_t i = 16; i <= 512; i *= 2) {
      if (2 * 2 * (i * t_.BaseM + i * t_.BaseN) < hw_info_.l1Size) {
        t_.BaseK = i;
      }
    }

    if (t_.BaseM <= 16 && k_ % 256 == 0) {
      t_.BaseK = 256;
    }
    t_.MmadM = t_.BaseM;
    t_.MmadK = (hw_info_.l0aSize / 2 / 2 / std::max(t_.BaseM, t_.BaseN)) / 16 * 16;
    t_.MmadN = t_.BaseN;
    while (t_.BaseK % t_.MmadK != 0) {
      t_.MmadK -= 16;
    }
    t_.MmadN = t_.BaseN;
    uint32_t maxCoreNum = 0;
    double best_cost_1 = m_ * n_;
    double best_cost_2 = m_ * n_;
    for (int i = 1; i <= std::min(hw_info_.coreNum, (m_ + t_.BaseM - 1) / t_.BaseM); i++) {
      for (int j = 1; j <= std::min(hw_info_.coreNum / i, (n_ + t_.BaseN - 1) / t_.BaseN); j++) {
        if (i * j >= maxCoreNum) {
          int LoopM = ((m_ + i - 1) / i + t_.BaseM - 1) / t_.BaseM * t_.BaseM;
          int LoopN = ((n_ + j - 1) / j + t_.BaseN - 1) / t_.BaseN * t_.BaseN;
          double cost_1 = LoopM * LoopN;
          double cost_2 = (LoopM > LoopN) ? LoopM / LoopN : LoopN / LoopM;
          if ((cost_1 < best_cost_1) || (cost_1 == best_cost_1 && cost_2 < best_cost_2)) {
            maxCoreNum = i * j;
            t_.BlockDimM = i;
            t_.BlockDimN = j;
            best_cost_1 = cost_1;
            best_cost_2 = cost_2;
          }
        }
      }
    }
  }

  std::vector<int> tiling_from_env = tiling::getMatMulTilingFromEnv();
  if (tiling_from_env.size() != 0) {
    MSOP_LOG(WARNING) << "Use INTERNAL_MATMUL_TILING";
    t_.BlockDimM = tiling_from_env[0];
    t_.BlockDimN = tiling_from_env[1];
    t_.BaseM = tiling_from_env[2];
    t_.BaseK = tiling_from_env[3];
    t_.BaseN = tiling_from_env[4];
    t_.MmadK = tiling_from_env[5];
    t_.MmadM = t_.BaseM;
    t_.MmadN = t_.BaseN;
  }

  t_.M = m_;
  t_.K = k_;
  t_.N = n_;

  t_.BlockTotal = t_.BlockDimM * t_.BlockDimN;
  t_.BlockLenM = ((t_.M + t_.BlockDimM - 1) / t_.BlockDimM + t_.BaseM - 1) / t_.BaseM * t_.BaseM;
  t_.BlockLenK = t_.K;
  t_.BlockLenN = ((t_.N + t_.BlockDimN - 1) / t_.BlockDimN + t_.BaseN - 1) / t_.BaseN * t_.BaseN;
  t_.BaseMNum = (t_.BlockLenM + t_.BaseM - 1) / t_.BaseM;
  t_.BaseKNum = (t_.BlockLenK + t_.BaseK - 1) / t_.BaseK;
  t_.BaseNNum = (t_.BlockLenN + t_.BaseN - 1) / t_.BaseN;
  t_.PartKInMmad = t_.MmadK / 16;
  t_.FractalKInBlockNum = t_.BlockLenK / t_.MmadK;

  t_.tilingId = tiling_id;
  block_dim = t_.BlockTotal;

  memcpy(tiling_addr, &t_, sizeof(CustomMatmulTilingData));
  return kAcmeOk;
}

static std::string MatMulLlmCustomDump(const tiling::CustomMatmulTilingData &tiling) {
  std::ostringstream oss;
  oss << "The detail of CustomMatmulTilingData: " << std::endl;
  oss << "BlockDimM = " << tiling.BlockDimM << std::endl;
  oss << "BlockDimN = " << tiling.BlockDimN << std::endl;
  oss << "BlockTotal = " << tiling.BlockTotal << std::endl;
  oss << "M = " << tiling.M << std::endl;
  oss << "K = " << tiling.K << std::endl;
  oss << "N = " << tiling.N << std::endl;
  oss << "BaseM = " << tiling.BaseM << std::endl;
  oss << "BaseK = " << tiling.BaseK << std::endl;
  oss << "BaseN = " << tiling.BaseN << std::endl;
  oss << "BlockLenM = " << tiling.BlockLenM << std::endl;
  oss << "BlockLenK = " << tiling.BlockLenK << std::endl;
  oss << "BlockLenN = " << tiling.BlockLenN << std::endl;
  oss << "BaseMNum = " << tiling.BaseMNum << std::endl;
  oss << "BaseKNum = " << tiling.BaseKNum << std::endl;
  oss << "BaseNNum = " << tiling.BaseNNum << std::endl;
  oss << "MmadM = " << tiling.MmadM << std::endl;
  oss << "MmadK = " << tiling.MmadK << std::endl;
  oss << "MmadN = " << tiling.MmadN << std::endl;
  oss << "FractalKInBlockNum = " << tiling.FractalKInBlockNum << std::endl;
  oss << "PartKInMmad = " << tiling.PartKInMmad << std::endl;
  oss << "TransA = " << tiling.TransA << std::endl;
  oss << "TransB = " << tiling.TransB << std::endl;
  oss << "shuffleFlag = " << tiling.shuffleFlag << std::endl;
  oss << "tilingId = "
                    << "0b" << std::bitset<32>(tiling.tilingId).to_string() << std::endl;
  oss << "sync_addr = " << tiling.sync_addr << std::endl;
  return oss.str();
}

static std::string MatMulPpDump(const tiling::PpMatmulTilingData &tiling) {
  std::ostringstream oss;
  oss << "batch = " << tiling.batch << std::endl;
  oss << "m = " << tiling.m << std::endl;
  oss << "k = " << tiling.k << std::endl;
  oss << "n = " << tiling.n << std::endl;
  oss << "m0 = " << tiling.m0 << std::endl;
  oss << "k0 = " << tiling.k0 << std::endl;
  oss << "n0 = " << tiling.n0 << std::endl;
  oss << "mLoop = " << tiling.mLoop << std::endl;
  oss << "kLoop = " << tiling.kLoop << std::endl;
  oss << "nLoop = " << tiling.nLoop << std::endl;
  oss << "coreLoop = " << tiling.coreLoop << std::endl;
  oss << "swizzlCount = " << tiling.swizzlCount << std::endl;
  oss << "tilingKey = " << tiling.tilingKey << std::endl;
  oss << "blockDim = " << tiling.blockDim << std::endl;
  oss << "swizzleDirect = " << tiling.swizzleDirect << std::endl;
  oss << "splitk = " << tiling.splitk << std::endl;
  oss << "enShuffleK = " << tiling.enShuffleK << std::endl;
  oss << "tilingId = "
                    << "0b" << std::bitset<32>(tiling.tilingId).to_string() << std::endl;
  oss << "sync_addr = " << tiling.sync_addr << std::endl;
  return oss.str();
}

std::string MatmulOp::DumpTiling(const RawHostAddr host_ptr) const {
  std::ostringstream oss;
  if (algo_ == MatMulAlgo::LLM_CUSTOM) {
    auto tiling = reinterpret_cast<const CustomMatmulTilingData *>(host_ptr);
    oss << MatMulLlmCustomDump(*tiling);
  } else {
    auto tiling = reinterpret_cast<const PpMatmulTilingData *>(host_ptr);
    oss << MatMulPpDump(*tiling);
  }
  return oss.str();
}

ShapeInfoList MatmulOp::InferShape(const ShapeInfoList &inputs_shape) const {
  ShapeInfoList shapes;
  auto m = (!param_.transpose_a) ? inputs_shape[0][0] : inputs_shape[0][1];
  auto n = (!param_.transpose_b) ? inputs_shape[1][1] : inputs_shape[1][0];
  shapes.emplace_back(ShapeInfo{m, n});
  return shapes;
}

REG_KERNEL_DTYPES(MatMul, 2, 1, TENSOR_DTYPE_FLOAT16, TENSOR_DTYPE_FLOAT16, TENSOR_DTYPE_FLOAT16);
REG_KERNEL_DTYPES(MatMul, 2, 1, TENSOR_DTYPE_BF16, TENSOR_DTYPE_BF16, TENSOR_DTYPE_BF16);
REG_KERNEL_DTYPES(MatMul, 3, 1, TENSOR_DTYPE_FLOAT16, TENSOR_DTYPE_FLOAT16, TENSOR_DTYPE_FLOAT16, TENSOR_DTYPE_FLOAT16);
REG_KERNEL_DTYPES(MatMul, 3, 1, TENSOR_DTYPE_BF16, TENSOR_DTYPE_BF16, TENSOR_DTYPE_FLOAT, TENSOR_DTYPE_BF16);
REG_KERNEL_DTYPES(MatMul, 4, 1, TENSOR_DTYPE_INT8, TENSOR_DTYPE_INT8, TENSOR_DTYPE_INT32, TENSOR_DTYPE_INT64, TENSOR_DTYPE_FLOAT16);
}  // namespace acme
}  // namespace mindspore