#ifndef MY_CUSTOM_H_
#define MY_CUSTOM_H_

#include "nnacl/custom_parameter.h"
#include "nnacl/tensor_c.h"

#ifdef __cplusplus
extern "C" {
#endif

int CustomKernel(TensorC *inputs, int input_num, TensorC *outputs, int output_num, CustomParameter *param);

#ifdef __cplusplus
}
#endif

#endif  // MY_CUSTOM_H_
