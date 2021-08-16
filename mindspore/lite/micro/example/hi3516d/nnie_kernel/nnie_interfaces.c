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
  if (model->astSeg[seg_id].enNetType == SVP_NNIE_NET_TYPE_ROI) {
    // run_box = true;
    // for (i = 0; i < input_size; i++) {
    //   if (!strcmp(input_name[i], "proposal")) {
    //     FillRoiPooling(inputs[i]);
    //     break;
    //   }
    // }
    // if (i == input_size) {
    //   LOGE("Can't find proposal out!");
    //   return RET_ERROR;
    // }
  } else if (inputs->size_ < 1 || inputs->size_ != model->astSeg[seg_id].u16SrcNum) {
    LOGE("Input Size Err!");
    return HI_FAILURE;
  }
  size_t i, j;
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
  if (run_box) {
    // for (i = 0; i < output_size; i++) {
    //   if (output_dtype[i] == NNIE_FLOAT32) {
    //     auto ptr_shape = (*outputs)[i]->shape();
    //     int max_roi_num = nnie_cfg_.param_.seg_data_[nnie_cfg_.run_idx_.seg_idx_ - 1].dst_[0].u32Num;
    //     ptr_shape.insert(ptr_shape.begin(), max_roi_num);
    //     (*outputs)[i]->set_shape(ptr_shape);
    //   } else {
    //     LOGE("Unsupported DataType!");
    //     return RET_ERROR;
    //   }
    // }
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
