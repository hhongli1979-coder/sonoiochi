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

#ifndef MINDSPORE_LITE_SRC_RUNTIME_AGENT_NNIE_NNIE_COMMON_H_
#define MINDSPORE_LITE_SRC_RUNTIME_AGENT_NNIE_NNIE_COMMON_H_
#include "hi_comm_svp.h"
#include "hi_nnie.h"
#include "mpi_nnie.h"
#include "ir/dtype/type_id.h"

namespace mindspore::lite {
#define NNIE_ALIGN_16 16
#define NNIE_ALIGN16(u32Num) ((u32Num + NNIE_ALIGN_16 - 1) / NNIE_ALIGN_16 * NNIE_ALIGN_16)

#define NNIE_ALIGN_32 32
#define NNIE_ALIGN32(u32Num) ((u32Num + NNIE_ALIGN_32 - 1) / NNIE_ALIGN_32 * NNIE_ALIGN_32)

#define NNIE_CONVERT_64BIT_ADDR(Type, Addr) (Type *)(HI_UL)(Addr)
#define NNIE_QUANT_BASE 4096

#define NNIE_EACH_SEG_STEP_ADDR_NUM 2
#define NNIE_REPORT_NAME_LENGTH 64

typedef struct {
  SVP_NNIE_MODEL_S model_;
  SVP_MEM_INFO_S model_buf_;  // store Model file
} NnieModel;
typedef struct {
  SVP_SRC_BLOB_S src_[SVP_NNIE_MAX_INPUT_NUM];
  SVP_DST_BLOB_S dst_[SVP_NNIE_MAX_OUTPUT_NUM];
} NnieSegData;

typedef struct {
  SVP_NNIE_MODEL_S *model_;
  HI_U32 task_buf_size_[SVP_NNIE_MAX_NET_SEG_NUM];
  SVP_MEM_INFO_S task_buf_;
  SVP_MEM_INFO_S tmp_buf_;
  SVP_MEM_INFO_S step_buf_;                         // store Lstm step info
  NnieSegData seg_data_[SVP_NNIE_MAX_NET_SEG_NUM];  // each seg's input and output blob
  SVP_NNIE_FORWARD_CTRL_S forward_ctrl_[SVP_NNIE_MAX_NET_SEG_NUM];
  SVP_NNIE_FORWARD_WITHBBOX_CTRL_S forward_with_bbox_ctrl_[SVP_NNIE_MAX_NET_SEG_NUM];
} NnieParam;

typedef struct {
  HI_VOID *data_ptr_;
  HI_U32 max_input_num_;
  HI_U32 max_roi_num_;
  HI_U64 step_vir_addr_[NNIE_EACH_SEG_STEP_ADDR_NUM *
                        SVP_NNIE_MAX_NET_SEG_NUM];  // virtual addr of LSTM's or RNN's step buffer
  SVP_NNIE_ID_E nnie_core_id_[SVP_NNIE_MAX_NET_SEG_NUM];
} NnieCfg;

typedef struct {
  HI_U32 seg_idx_;
  HI_U32 node_idx_;
} NnieDataIndex;

typedef struct {
  HI_U32 src_size_[SVP_NNIE_MAX_INPUT_NUM];
  HI_U32 dst_size_[SVP_NNIE_MAX_OUTPUT_NUM];
} NnieBlobSize;

typedef struct {
  NnieModel model_;
  NnieParam param_;
  NnieCfg cfg_;
  NnieDataIndex run_idx_;
} NnieRunCfg;

int NnieCommCreate(NnieRunCfg *nnie_run_cfg, char *model_buf, int size);

void NnieCommDelete(NnieParam *pstNnieParamm, NnieModel *nnie_model);

int NnieCommRun(NnieRunCfg *nnie_run_cfg);

int NnieCommFillData(NnieRunCfg *nnie_run_cfg, void *data, TypeId dtype, int *shape, int size, int id);

int NnieCommGetOutputData(NnieRunCfg *nnie_run_cfg, float *data, int *shape, int size, int id);

}  // namespace mindspore::lite

#endif  // MINDSPORE_LITE_SRC_RUNTIME_AGENT_NNIE_NNIE_COMMON_H_
