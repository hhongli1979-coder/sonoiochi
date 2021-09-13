#include "nnie_micro.h"
#include <vector>
#include <string>
#include <cstdio>
#include <cstdlib>
#include <algorithm>
#include <numeric>
#include <map>
#include "nnie_interfaces.h"
#include "proposal.h"
#include "ir/dtype/type_id.h"

constexpr auto ENV_TIME_STEP = "TIME_STEP";
constexpr auto ENV_MAX_ROI_NUM = "MAX_ROI_NUM";
#define MAX_SIZE 1024

static std::map<int, size_t> data_type_size_map = {{mindspore::kNumberTypeInt8, sizeof(int8_t)},
                                                   {mindspore::kNumberTypeUInt8, sizeof(uint8_t)},
                                                   {mindspore::kNumberTypeFloat32, sizeof(float)}};

int MakeTensorList(TensorC *tensors, int tensor_num, NnieTensors *tensor_list) {
  if (tensor_num > MAX_TENSOR_NUM) {
    printf("tensors' number is larger than 16\n");
    return -1;
  }
  tensor_list->size_ = tensor_num;
  for (int i = 0; i < tensor_num; ++i) {
    tensor_list->data_[i] = tensors[i].data_;
    tensor_list->shape_[i] = tensors[i].shape_;
    tensor_list->shape_len_[i] = tensors[i].shape_size_;
    tensor_list->name_[i] = tensors[i].name_;
    switch (tensors[i].data_type_) {
      case mindspore::kNumberTypeInt8:
        tensor_list->dtype_[i] = NNIE_INT8;
        break;
      case mindspore::kNumberTypeUInt8:
        tensor_list->dtype_[i] = NNIE_UINT8;
        break;
      case mindspore::kNumberTypeFloat32:
        tensor_list->dtype_[i] = NNIE_FLOAT32;
        break;
      default:
        printf("The tensor's data type is unsupported, %d\n", tensors[i].data_type_);
        return -1;
    }
  }
  return 0;
}

static bool GetIntCustomAttr(const char *key, int *value, CustomParameter *param) {
  for (int i = 0; i < param->attr_num; ++i) {
    if (!strcmp(param->attr_name[i], key)) {
      *value = atoi(param->attr_data[i]);
      return true;
    }
  }
  return false;
}

static int GetIntEnv(const char *env_key, int default_data) {
  auto *env_data = std::getenv(env_key);
  int result = default_data;
  if (env_data != nullptr) {
    auto iter = std::find_if(env_data, env_data + strlen(env_data), [](char val) { return val < '0' || val > '9'; });
    if (iter != env_data) {
      *iter = '\0';
      result = atoi(env_data);
    } else {
      printf("%s ENV is invalid, now set to default value %d", env_key, default_data);
    }
  } else {
    printf("%s ENV is invalid, now set to default value %d", env_key, default_data);
  }
  return result;
}

static int NnieKernel(TensorC *inputs, int input_num, TensorC *outputs, int output_num, CustomParameter *param) {
  int id;
  if (!GetIntCustomAttr("id", &id, param)) {
    printf("Not find the id attr!\n");
    return -1;
  }

  static NnieHandle handle = {
    .load_model_ = 0,
    .roi_used_ = 0,
  };
  handle.model_buf_ = (char *)inputs[input_num - 1].data_;
  if (data_type_size_map.find(inputs[input_num - 1].data_type_) == data_type_size_map.end()) {
    printf("Unsupported data type: %d\n", inputs[input_num - 1].data_type_);
    return -1;
  }
  size_t data_type_size = data_type_size_map.at(inputs[input_num - 1].data_type_);
  handle.buf_size_ =
    std::accumulate(inputs[input_num - 1].shape_, inputs[input_num - 1].shape_ + inputs[input_num - 1].shape_size_,
                    data_type_size, std::multiplies<int>());
  handle.cfg_.run_idx_.seg_idx_ = id;
  NnieTensors input_list;
  if (MakeTensorList(inputs, input_num - 1, &input_list)) return -1;
  if (!handle.load_model_) {
    handle.cfg_.cfg_.max_roi_num_ = GetIntEnv(ENV_MAX_ROI_NUM, 300);
    handle.cfg_.cfg_.step_ = GetIntEnv(ENV_TIME_STEP, 1);
    if (NnieInit(&handle, &input_list) != HI_SUCCESS) return -1;
    handle.load_model_ = 1;
  }
  if (NnieFillData(&handle, &input_list) != HI_SUCCESS) return -1;
  NnieTensors output_list;
  if (MakeTensorList(outputs, output_num, &output_list)) return -1;
  if (NnieRun(&handle, &output_list) != HI_SUCCESS) return -1;
  return 0;
}

static int ProposalKernel(TensorC *inputs, int input_num, TensorC *outputs, int output_num, CustomParameter *param) {
  int ndims, image_height, image_width;
  if (!GetIntCustomAttr("proposal_id", &ndims, param)) {
    printf("Can't find the proposal_id attr!\n");
    return -1;
  }
  if (!GetIntCustomAttr("image_height", &image_height, param)) {
    printf("Can't find the image_height attr!\n");
    return -1;
  }
  if (!GetIntCustomAttr("image_width", &image_width, param)) {
    printf("Can't find the image_width attr!\n");
    return -1;
  }
  NnieTensors input_list, output_list;
  if (MakeTensorList(inputs, input_num, &input_list) || MakeTensorList(outputs, output_num, &output_list)) return -1;
  input_list.size_ = 0;
  std::vector<std::string> proposal_input{"rpn_cls_score", "rpn_bbox_pred"};
  for (int i = 0; i < proposal_input.size(); ++i) {
    for (int j = 0; j < input_num; ++j) {
      if (proposal_input[i] == inputs[j].name_) {
        input_list.data_[i] = input_list.data_[j];
        input_list.shape_[i] = input_list.shape_[j];
        input_list.shape_len_[i] = input_list.shape_len_[j];
        input_list.name_[i] = input_list.name_[j];
        input_list.dtype_[i] = input_list.dtype_[j];
        ++input_list.size_;
      }
    }
  }
  int max_roi_num_int = GetIntEnv(ENV_MAX_ROI_NUM, 300);
  ProposalParam pparam;
  memset(&pparam, 0, sizeof(ProposalParam));
  if (ProposalInit(&pparam, &input_list, max_roi_num_int, image_height, image_width)) {
    printf("proposal init failed!\n");
    return -1;
  }
  if (ProposalRun(&input_list, &output_list, &pparam)) {
    printf("proposal run failed!\n");
    return -1;
  }

  ProposalDeInit(&pparam);
  return 0;
}

int CustomKernel(TensorC *inputs, int input_num, TensorC *outputs, int output_num, CustomParameter *param) {
  if (!strcmp(param->type, "NNIE")) {
    return NnieKernel(inputs, input_num, outputs, output_num, param);
  } else if (!strcmp(param->type, "Proposal")) {
    return ProposalKernel(inputs, input_num, outputs, output_num, param);
  } else {
    printf("Unknown custom op type: %s\n", param->type);
    return -1;
  }
}
