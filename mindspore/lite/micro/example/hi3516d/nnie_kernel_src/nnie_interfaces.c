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

#include "nnie_interfaces.h"
#include "nnie_print.h"
#include "include/hi_common.h"
#include "include/hi_comm_vb.h"
#include "include/mpi_sys.h"
#include "include/mpi_vb.h"

static int SvpSysInit() {
  HI_S32 ret = HI_SUCCESS;
  VB_CONFIG_S struVbConf;

  HI_MPI_SYS_Exit();
  HI_MPI_VB_Exit();

  memset(&struVbConf, 0, sizeof(VB_CONFIG_S));
  struVbConf.u32MaxPoolCnt = 2;
  struVbConf.astCommPool[1].u64BlkSize = 768 * 576 * 2;
  struVbConf.astCommPool[1].u32BlkCnt = 1;

  ret = HI_MPI_VB_SetConfig((const VB_CONFIG_S *)&struVbConf);
  if (HI_SUCCESS != ret) {
    LOGE("HI_MPI_VB_SetConf failed!");
    return HI_FAILURE;
  }

  ret = HI_MPI_VB_Init();
  if (HI_SUCCESS != ret) {
    LOGE("HI_MPI_VB_Init failed!");
    return HI_FAILURE;
  }

  ret = HI_MPI_SYS_Init();
  if (HI_SUCCESS != ret) {
    LOGE("HI_MPI_SYS_Init failed!");
    return HI_FAILURE;
  }

  return HI_SUCCESS;
}

static int SvpSysExit() {
  HI_S32 ret = HI_SUCCESS;

  ret = HI_MPI_SYS_Exit();
  if (HI_SUCCESS != ret) {
    LOGE("HI_MPI_SYS_Exit failed!");
    return HI_FAILURE;
  }

  ret = HI_MPI_VB_Exit();
  if (HI_SUCCESS != ret) {
    LOGE("HI_MPI_VB_Exit failed!");
    return HI_FAILURE;
  }

  return HI_SUCCESS;
}

static int FillRoiPooling(NnieRunCfg *cfg, NnieTensors *inputs, int idx) {
  int *roi_shape = inputs->shape_[idx];
  if (roi_shape[1] != NNIE_COORDI_NUM) {
    LOGE("Roi shape err!");
    return HI_FAILURE;
  }

  if (roi_shape[0] > (int64_t)(cfg->cfg_.max_roi_num_)) {
    LOGE("NNIE_RUNTIME_CONFIG_PATH: The maximum [max_roi_num] value set is less than the actual value: %d < %d.",
         cfg->cfg_.max_roi_num_, (int)(roi_shape[0]));
    return HI_FAILURE;
  }
  cfg->param_.rpn_bbox_.unShape.stWhc.u32Height = roi_shape[0];
  HI_U32 dst_stride = cfg->param_.rpn_bbox_.u32Stride;
  HI_S32 *proposal_result = NNIE_CONVERT_64BIT_ADDR(HI_S32, cfg->param_.rpn_bbox_.u64VirAddr);
  float *float_src_data = (float *)(inputs->data_[idx]);

  for (size_t j = 0; j < cfg->param_.rpn_bbox_.unShape.stWhc.u32Height; j++) {
    proposal_result[dst_stride / sizeof(HI_U32) * j] = *(float_src_data++) * NNIE_QUANT_BASE;
    proposal_result[dst_stride / sizeof(HI_U32) * j + 1] = *(float_src_data++) * NNIE_QUANT_BASE;
    proposal_result[dst_stride / sizeof(HI_U32) * j + 2] = *(float_src_data++) * NNIE_QUANT_BASE;
    proposal_result[dst_stride / sizeof(HI_U32) * j + 3] = *(float_src_data++) * NNIE_QUANT_BASE;
  }
  NnieMemFlushCache(cfg->param_.rpn_bbox_.u64PhyAddr,
                    NNIE_CONVERT_64BIT_ADDR(HI_VOID, cfg->param_.rpn_bbox_.u64VirAddr),
                    dst_stride * cfg->param_.rpn_bbox_.unShape.stWhc.u32Height);

  return HI_SUCCESS;
}

int NnieInit(NnieHandle *h, NnieTensors *inputs) {
  if (SvpSysInit() != HI_SUCCESS) return HI_FAILURE;
  if (NnieCommCreate(&h->cfg_, h->model_buf_, h->buf_size_, inputs->shape_, inputs->shape_len_, inputs->name_,
                     inputs->size_) != HI_SUCCESS) {
    NnieCommDelete(&h->cfg_.param_, &h->cfg_.model_);
    SvpSysExit();
    return HI_FAILURE;
  }
  return HI_SUCCESS;
}

int NnieFillData(NnieHandle *h, NnieTensors *inputs) {
  SVP_NNIE_MODEL_S *model = h->cfg_.param_.model_;
  unsigned int seg_id = h->cfg_.run_idx_.seg_idx_;
  bool run_box = false;
  size_t i, j;
  if (model->astSeg[seg_id].enNetType == SVP_NNIE_NET_TYPE_ROI) {
    run_box = true;
    for (i = 0; i < inputs->size_; i++) {
      if (!strcmp(inputs->name_[i], "proposal")) {
        if (FillRoiPooling(&h->cfg_, inputs, i)) return HI_FAILURE;
        break;
      }
    }
    if (i == inputs->size_) {
      LOGE("Can't find proposal out!");
      return HI_FAILURE;
    }
  } else if (inputs->size_ < 1 || inputs->size_ != model->astSeg[seg_id].u16SrcNum) {
    LOGE("Input Size Err!");
    return HI_FAILURE;
  }

  for (i = 0; i < model->astSeg[seg_id].u16SrcNum; i++) {
    if (h->cfg_.param_.mem_cfg_.seg_[seg_id].src_node_[i]) {
      continue;
    }
    j = GetFillIndex(inputs->name_, inputs->size_, model->astSeg[seg_id].astSrcNode[i].szName);
    if (j == inputs->size_) {
      if (run_box && !strcmp(inputs->name_[i], "proposal")) {
        continue;
      } else {
        j = i;
        LOGW("input tensor name(%s) can't match wk node name(%s).", inputs->name_[i],
             model->astSeg[seg_id].astSrcNode[i].szName);
      }
    }

    if (NnieCommFillData(&h->cfg_, inputs->data_[j], inputs->dtype_[j], inputs->shape_[j], inputs->shape_len_[j], i) !=
        HI_SUCCESS) {
      LOGE("FillData failed!");
      return HI_FAILURE;
    }
  }
  return HI_SUCCESS;
}

int NnieRun(NnieHandle *h, NnieTensors *outputs) {
  SVP_NNIE_MODEL_S *model = h->cfg_.param_.model_;
  unsigned int seg_id = h->cfg_.run_idx_.seg_idx_;
  bool run_box = false;
  int i, j;
  if (model->astSeg[seg_id].enNetType == SVP_NNIE_NET_TYPE_ROI) {
    run_box = true;
  }

  if (NnieCommRun(&h->cfg_, run_box)) {
    LOGE("Nnie Run Fail!");
    return HI_FAILURE;
  }

  // Get output data
  if (outputs->size_ != model->astSeg[seg_id].u16DstNum) {
    LOGE("seg%d: %d output tensors are required, but there are %d outputs.", seg_id, model->astSeg[seg_id].u16DstNum,
         outputs->size_);
    return HI_FAILURE;
  }
  for (i = 0; i < model->astSeg[seg_id].u16DstNum; i++) {
    if (h->cfg_.param_.mem_cfg_.seg_[seg_id].dst_node_[i]) {
      continue;
    }
    j = GetFillIndex(outputs->name_, outputs->size_, model->astSeg[seg_id].astDstNode[i].szName);
    if (j == outputs->size_) {
      j = i;
      LOGW("output tensor name(%s) can't match wk node name(%s).", outputs->name_[j],
           model->astSeg[seg_id].astDstNode[i].szName);
    }
    if (outputs->dtype_[j] == NNIE_FLOAT32) {
      if (NnieCommGetOutputData(&h->cfg_, (float *)outputs->data_[j], outputs->shape_[j], outputs->shape_len_[j], i) !=
          HI_SUCCESS) {
        return HI_FAILURE;
      }
    } else {
      LOGE("Unsupported DataType!");
      return HI_FAILURE;
    }
  }
  return HI_SUCCESS;
}

void NnieClose(NnieHandle *h) {
  NnieCommDelete(&h->cfg_.param_, &h->cfg_.model_);
  h->load_model_ = 0;
  SvpSysExit();
}
