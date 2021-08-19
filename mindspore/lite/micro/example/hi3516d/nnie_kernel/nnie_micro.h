#ifndef MY_CUSTOM_H_
#define MY_CUSTOM_H_

#include "custom_params.h"

#ifdef __cplusplus
extern "C" {
#endif

int NnieKernel(CustomTensor *inputs, int input_num, CustomTensor *outputs, int output_num, CustomParams *param);

#ifdef __cplusplus
}
#endif

#endif  // MY_CUSTOM_H_
