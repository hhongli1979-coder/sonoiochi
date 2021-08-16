#include "my_custom.h"
#include "nnie_interfaces.h"
#include "ops_generated.h"
#include "type_id.h"
#include <stdio.h>

#define MAX_SIZE 1024
#define MAX_TENSOR_NUM 16

using mindspore::schema::Custom;

static bool GetCustomAttr(char *buf, int buf_size, const Custom *op, const char *attr) {
  int attr_size;
  for (size_t i = 0; i < op->attr()->size(); i++) {
    if (!strcmp(op->attr()->Get(i)->name()->c_str(), attr)) {
      auto output_info = op->attr()->Get(i)->data();
      attr_size = static_cast<int>(output_info->size());
      if (attr_size >= buf_size) {
        printf("attr size is too big\n");
        return false;
      }
      for (int j = 0; j < attr_size; j++) {
        buf[j] = static_cast<char>(output_info->Get(j));
      }
      buf[attr_size] = 0;
      return true;
    }
  }
  return false;
}

int TensorTrans(CustomTensor *custom_tensors, NnieTensors *tensor_list, int num) {
  tensor_list->data_ = (void **)malloc(num * sizeof(void *));
  tensor_list->name_ = (char **)malloc(num * sizeof(char *));
  tensor_list->shape_ = (int **)malloc(num * sizeof(int *));
  tensor_list->shape_len_ = (int *)malloc(num * sizeof(int));
  tensor_list->dtype_ = (NnieDataType *)malloc(num * sizeof(NnieDataType));
  tensor_list->size_ = num;
  for (int i = 0; i < num; ++i) {
    tensor_list->data_[i] = custom_tensors[i].data_;
    tensor_list->shape_[i] = custom_tensors[i].shape_;
    tensor_list->shape_len_[i] = custom_tensors[i].shape_size_;
    tensor_list->name_[i] = custom_tensors[i].name_;
    switch (custom_tensors[i].data_type_) {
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
        printf("The tensor's data type is unsupported, %d\n", custom_tensors[i].data_type_);
        return -1;
    }
  }
  return 0;
}

int CustomOpRun(CustomTensor *inputs, int input_num, CustomTensor *outputs, int output_num,
                const unsigned char *primitive) {
  auto prim = flatbuffers::GetRoot<Custom>(primitive);
  if (prim->type()->str() != "NNIE") {
    printf("Type name should be \"NNIE\"\n");
    return -1;
  }
  char buf[MAX_SIZE];
  int ret = GetCustomAttr(buf, MAX_SIZE, prim, "id");
  if (!ret) {
    printf("The primitive should have \'id\' attr\n");
    return -1;
  }
  int id = atoi(buf);
  ret = GetCustomAttr(buf, MAX_SIZE, prim, "ForwardWithBbox");
  printf("type: %s, id: %d\n", prim->type()->c_str(), id);

  static NnieHandle handle = {
    .load_model_ = 0,
    .roi_used_ = 0,
  };
  handle.model_buf_ = (char *)inputs[input_num - 1].data_;
  handle.buf_size_ = inputs[input_num - 1].data_size_;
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