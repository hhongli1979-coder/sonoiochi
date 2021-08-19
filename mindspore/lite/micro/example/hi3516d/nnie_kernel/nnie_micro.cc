#include "nnie_micro.h"
#include "nnie_interfaces.h"
#include "type_id.h"
#include <stdio.h>

#define MAX_SIZE 1024
#define MAX_TENSOR_NUM 16

int TensorTrans(CustomTensor *custom_tensors, NnieTensors *tensor_list, int num) {
  tensor_list->data_ = (void **)malloc(num * sizeof(void *));
  tensor_list->name_ = (char **)malloc(num * sizeof(char *));
  tensor_list->shape_ = (int **)malloc(num * sizeof(int *));
  tensor_list->shape_len_ = (int *)malloc(num * sizeof(int));
  tensor_list->dtype_ = (NnieDataType *)malloc(num * sizeof(NnieDataType));
  tensor_list->size_ = num;
  for (int i = 0; i < num; ++i) {
    tensor_list->data_[i] = custom_tensors[i].data;
    tensor_list->shape_[i] = custom_tensors[i].shape;
    tensor_list->shape_len_[i] = custom_tensors[i].shape_size;
    tensor_list->name_[i] = custom_tensors[i].name;
    switch (custom_tensors[i].data_type) {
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
        printf("The tensor's data type is unsupported, %d\n", custom_tensors[i].data_type);
        return -1;
    }
  }
  return 0;
}

int NnieKernel(CustomTensor *inputs, int input_num, CustomTensor *outputs, int output_num, CustomParams *param) {
  if (strcmp(param->type, "NNIE")) {
    printf("Custom Primitive's type name should be NNIE, but actual is %s\n", param->type);
    return -1;
  }

  int id = -1, i = 0;
  for (i = 0; i < param->attr_num; ++i) {
    if (!strcmp(param->attr_name[i], "id")) {
      id = atoi(param->attr_data[i]);
      break;
    }
  }
  if (i == param->attr_num) {
    printf("Not find the id attr!\n");
    return -1;
  }

  static NnieHandle handle = {
    .load_model_ = 0,
    .roi_used_ = 0,
  };
  handle.model_buf_ = (char *)inputs[input_num - 1].data;
  handle.buf_size_ = inputs[input_num - 1].data_size;
  NnieTensors input_list;
  if (TensorTrans(inputs, &input_list, input_num - 1)) return -1;
  if (!handle.load_model_) {
    if (NnieInit(&handle, &input_list) != HI_SUCCESS) return -1;
    if (handle.cfg_.run_idx_.seg_idx_ != id) {
      printf("The first nnie seg id should be 1!\n");
      return -1;
    }
    handle.load_model_ = 1;
  }
  if (NnieFillData(&handle, &input_list) != HI_SUCCESS) return -1;
  NnieTensors output_list;
  if (TensorTrans(outputs, &output_list, output_num)) return -1;
  if (NnieRun(&handle, &output_list) != HI_SUCCESS) return -1;
  return 0;
}