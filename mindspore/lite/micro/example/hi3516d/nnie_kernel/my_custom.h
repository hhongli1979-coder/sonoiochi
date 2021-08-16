#ifndef MY_CUSTOM_H_
#define MY_CUSTOM_H_

#include "custom_tensor.h"

#ifdef __cplusplus
extern "C" {
#endif

int CustomOpRun(CustomTensor *inputs, int input_num, CustomTensor *outputs, int output_num,
                const unsigned char *primitive);

#ifdef __cplusplus
}
#endif

#endif  // MY_CUSTOM_H_
