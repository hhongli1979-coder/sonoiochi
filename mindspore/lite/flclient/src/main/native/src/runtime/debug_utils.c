/**
 * Copyright 2020 Huawei Technologies Co., Ltd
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

#include <stdbool.h>
#include <inttypes.h>
#include "debug_utils.h"
#define UP_DIV(x, y) (((x) + (y) - (1)) / (y))

static const int kPrintNums = 20;
static const int kLineSplitNum = 44;
static const int kLineNum = 45;
unsigned int GetTensorElementSize(const MicroTensor *tensor) {
  unsigned int ans = 1;
  if (tensor->format == Format_NC4HW4) {
    for (unsigned int i = 0; i < tensor->ndim; ++i) {
      unsigned int dim = tensor->dim[i];
      if (i == 1) {
        dim = UP_DIV(dim, 4) * 4;
      }
      ans *= dim;
    }
  } else {
    for (unsigned int i = 0; i < tensor->ndim; ++i) {
      ans *= tensor->dim[i];
    }
  }
  return ans;
}

static const char *const TypeNames[] = {"DT_FLOAT", "DT_FLOAT16", "DT_INT8",   "DT_INT32", "DT_UINT8",     "DT_INT16",
                                        "",         "",           "DT_UINT32", "DT_INT64", "DT_UINT16",    "",
                                        "",         "",           "",          "",         "DT_UNDEFINED", ""};

const char *EnumNameFormat(enum Format e) {
  switch (e) {
    case Format_NCHW:
      return "NCHW";
    case Format_NHWC:
      return "NHWC";
    case Format_HWKC:
      return "HWKC";
    case Format_HWCK:
      return "HWCK";
    case Format_KCHW:
      return "KCHW";
    case Format_CKHW:
      return "CKHW";
    case Format_KHWC:
      return "KHWC";
    case Format_CHWK:
      return "CHWK";
    case Format_NC4HW4:
      return "NC4HW4";
    case Format_NUM_OF_FORMAT:
      return "NUM_OF_FORMAT";
    default:
      return "";
  }
}
static void PrintTensor_U8(const void *data, unsigned int size, FILE *output_file, bool isChangeLine) {
  if (output_file == NULL) {
    uint8_t *str = (uint8_t *)data;
    uint8_t c;
    for (unsigned int i = 0; i < size - 1; ++i) {
      c = str[i];
      printf(" %u,", c);
    }
    if (size > 0) {
      c = str[size - 1];
      printf(" %d,", c);
    }
    printf("\n\n");
    return;
  }
  uint8_t *str = (uint8_t *)data;
  uint8_t c;
  for (unsigned int i = 0; i < size - 1; ++i) {
    c = str[i];
    if (isChangeLine) {
      fprintf(output_file, " %u,", c);
      if (i % kLineNum == kLineSplitNum) {
        fprintf(output_file, "\n");
      }
    } else {
      fprintf(output_file, "%u ", c);
    }
  }
  if (size > 0) {
    c = str[size - 1];
    fprintf(output_file, " %u", c);
  }
  fprintf(output_file, "\n");
}
static void PrintTensor_8(const void *data, unsigned int size, FILE *output_file, bool isChangeLine) {
  if (output_file == NULL) {
    int8_t *str = (int8_t *)data;
    int8_t c;
    for (unsigned int i = 0; i < size - 1; ++i) {
      c = str[i];
      printf(" %d,", c);
    }
    if (size > 0) {
      c = str[size - 1];
      printf(" %d,", c);
    }
    printf("\n\n");
    return;
  }
  int8_t *str = (int8_t *)data;
  int8_t c;
  for (unsigned int i = 0; i < size - 1; ++i) {
    c = str[i];
    if (isChangeLine) {
      fprintf(output_file, " %d,", c);
      if (i % kLineNum == kLineSplitNum) {
        fprintf(output_file, "\n");
      }
    } else {
      fprintf(output_file, "%d ", c);
    }
  }
  if (size > 0) {
    c = str[size - 1];
    fprintf(output_file, " %d", c);
  }
  fprintf(output_file, "\n");
}
static void PrintTensor_U16(const void *data, unsigned int size, FILE *output_file, bool isChangeLine) {
  if (output_file == NULL) {
    uint16_t *str = (uint16_t *)data;
    uint16_t c;
    for (unsigned int i = 0; i < size - 1; ++i) {
      c = str[i];
      printf(" %u,", c);
    }
    if (size > 0) {
      c = str[size - 1];
      printf(" %d,", c);
    }
    printf("\n\n");
    return;
  }
  uint16_t *str = (uint16_t *)data;
  uint16_t c;
  for (unsigned int i = 0; i < size - 1; ++i) {
    c = str[i];
    if (isChangeLine) {
      fprintf(output_file, " %u,", c);
      if (i % kLineNum == kLineSplitNum) {
        fprintf(output_file, "\n");
      }
    } else {
      fprintf(output_file, "%u ", c);
    }
  }
  if (size > 0) {
    c = str[size - 1];
    fprintf(output_file, " %u", c);
  }
  fprintf(output_file, "\n");
}
static void PrintTensor_16(const void *data, unsigned int size, FILE *output_file, bool isChangeLine) {
  if (output_file == NULL) {
    int16_t *str = (int16_t *)data;
    int16_t c;
    for (unsigned int i = 0; i < size - 1; ++i) {
      c = str[i];
      printf(" %d,", c);
    }
    if (size > 0) {
      c = str[size - 1];
      printf(" %d,", c);
    }
    printf("\n\n");
    return;
  }
  int16_t *str = (int16_t *)data;
  int16_t c;
  for (unsigned int i = 0; i < size - 1; ++i) {
    c = str[i];
    if (isChangeLine) {
      fprintf(output_file, " %d,", c);
      if (i % kLineNum == kLineSplitNum) {
        fprintf(output_file, "\n");
      }
    } else {
      fprintf(output_file, "%d ", c);
    }
  }
  if (size > 0) {
    c = str[size - 1];
    fprintf(output_file, " %d", c);
  }
  fprintf(output_file, "\n");
}
static void PrintTensor_U32(const void *data, unsigned int size, FILE *output_file, bool isChangeLine) {
  if (output_file == NULL) {
    uint32_t *str = (uint32_t *)data;
    uint32_t c;
    for (unsigned int i = 0; i < size - 1; ++i) {
      c = str[i];
      printf(" %u,", c);
    }
    if (size > 0) {
      c = str[size - 1];
      printf(" %u,", c);
    }
    printf("\n\n");
    return;
  }
  uint32_t *str = (uint32_t *)data;
  uint32_t c;
  for (unsigned int i = 0; i < size - 1; ++i) {
    c = str[i];
    if (isChangeLine) {
      fprintf(output_file, " %u,", c);
      if (i % kLineNum == kLineSplitNum) {
        fprintf(output_file, "\n");
      }
    } else {
      fprintf(output_file, "%u ", c);
    }
  }
  if (size > 0) {
    c = str[size - 1];
    fprintf(output_file, " %u", c);
  }
  fprintf(output_file, "\n");
}
static void PrintTensor_32(const void *data, unsigned int size, FILE *output_file, bool isChangeLine) {
  if (output_file == NULL) {
    int32_t *str = (int32_t *)data;
    int32_t c;
    for (unsigned int i = 0; i < size - 1; ++i) {
      c = str[i];
      printf(" %d,", c);
    }
    if (size > 0) {
      c = str[size - 1];
      printf(" %d,", c);
    }
    printf("\n\n");
    return;
  }
  int32_t *str = (int32_t *)data;
  int32_t c;
  for (unsigned int i = 0; i < size - 1; ++i) {
    c = str[i];
    if (isChangeLine) {
      fprintf(output_file, "%d,", c);
      if (i % kLineNum == kLineSplitNum) {
        fprintf(output_file, "\n");
      }
    } else {
      fprintf(output_file, "%d ", c);
    }
  }
  if (size > 0) {
    c = str[size - 1];
    fprintf(output_file, " %d", c);
  }
  fprintf(output_file, "\n");
}
static void PrintTensor_64(const void *data, unsigned int size, FILE *output_file, bool isChangeLine) {
  if (output_file == NULL) {
    int64_t *str = (int64_t *)data;
    int64_t c;
    for (unsigned int i = 0; i < size - 1; ++i) {
      c = str[i];
      printf(" %" PRIu64 ",\n", c);
    }
    if (size > 0) {
      c = str[size - 1];
      printf(" %" PRIu64 ",\n", c);
    }
    printf("\n\n");
    return;
  }
  int64_t *str = (int64_t *)data;
  int64_t c;
  for (unsigned int i = 0; i < size - 1; ++i) {
    c = str[i];
    if (isChangeLine) {
      fprintf(output_file, " %" PRIu64 ",\n", c);
      if (i % kLineNum == kLineSplitNum) {
        fprintf(output_file, "\n");
      }
    } else {
      fprintf(output_file, " %" PRIu64 ",\n", c);
    }
  }
  if (size > 0) {
    c = str[size - 1];
    fprintf(output_file, " %" PRIu64 ",\n", c);
  }
  fprintf(output_file, "\n");
}

static void PrintTensor_fp(const void *data, unsigned int size, FILE *output_file, bool isChangeLine) {
  if (output_file == NULL) {
    float *str = (float *)data;
    float c;
    for (unsigned int i = 0; i < size - 1; ++i) {
      c = str[i];
      printf("%f,", c);
      if (i % kLineNum == kLineSplitNum) {
        printf(" \n");
      }
    }
    if (size > 0) {
      c = str[size - 1];
      printf(" %f", c);
    }
    printf("\n\n");
    return;
  }
  float *str = (float *)data;
  float c;
  for (unsigned int i = 0; i < size - 1; ++i) {
    c = str[i];
    if (isChangeLine) {
      fprintf(output_file, " %0.15f,", c);
      if (i % kLineNum == kLineSplitNum) {
        fprintf(output_file, "\n");
      }
    } else {
      fprintf(output_file, "%f ", c);
    }
  }
  if (size > 0) {
    c = str[size - 1];
    fprintf(output_file, " %f", c);
  }
  fprintf(output_file, "\n");
}

void PrintTensor(MicroTensor *tensor, FILE *output_file, int isInput) {
  if (output_file != NULL) {
    const char *tips = NULL;
    if (isInput) {
      tips = "input";
    } else {
      tips = "output";
    }
    fprintf(output_file, "%s ", tips);
    for (int i = 0; i < tensor->ndim; ++i) {
      fprintf(output_file, "%u, ", tensor->dim[i]);
    }
    fprintf(output_file, "\n");

    const char *type = TypeNames[tensor->type];
    const char *format = EnumNameFormat(tensor->format);
    unsigned int tensorSize = GetTensorElementSize(tensor);
    fprintf(output_file, "%s type:%s\tformat:%s\telementSize: %u\n", tips, type, format, tensorSize);
    fprintf(output_file, "%s Data:\n", tips);
    switch ((enum DataType)tensor->type) {
      case DataType_DT_FLOAT:
        PrintTensor_fp(tensor->data, tensorSize, output_file, true);
        break;
      case DataType_DT_FLOAT16:
        PrintTensor_fp(tensor->data, tensorSize, output_file, true);
        break;
      case DataType_DT_INT8:
        PrintTensor_8(tensor->data, tensorSize, output_file, true);
        break;
      case DataType_DT_INT32:
        PrintTensor_32(tensor->data, tensorSize, output_file, true);
        break;
      case DataType_DT_UINT8:
        PrintTensor_U8(tensor->data, tensorSize, output_file, true);
        break;
      case DataType_DT_INT16:
        PrintTensor_16(tensor->data, tensorSize, output_file, true);
        break;
      case DataType_DT_UINT32:
        PrintTensor_U32(tensor->data, tensorSize, output_file, true);
        break;
      case DataType_DT_INT64:
        PrintTensor_64(tensor->data, tensorSize, output_file, true);
        break;
      case DataType_DT_UINT16:
        PrintTensor_U16(tensor->data, tensorSize, output_file, true);
        break;
      default:
        fprintf(output_file, "data type is not supported.\n\n\n");
    }
    (void)fflush(output_file);
  }
}

void PrintSomeTensorDatas(MicroTensor *tensor) {
  if (tensor == NULL) {
    return;
  }
  unsigned int tensorSize = GetTensorElementSize(tensor);
  FILE *output_file = NULL;
  if (tensorSize > kPrintNums) {
    tensorSize = kPrintNums;
  }
  switch ((enum DataType)tensor->type) {
    case DataType_DT_FLOAT:
      PrintTensor_fp(tensor->data, tensorSize, output_file, true);
      break;
    case DataType_DT_FLOAT16:
      PrintTensor_fp(tensor->data, tensorSize, output_file, true);
      break;
    case DataType_DT_INT8:
      PrintTensor_8(tensor->data, tensorSize, output_file, true);
      break;
    case DataType_DT_INT32:
      PrintTensor_32(tensor->data, tensorSize, output_file, true);
      break;
    case DataType_DT_UINT8:
      PrintTensor_U8(tensor->data, tensorSize, output_file, true);
      break;
    case DataType_DT_INT16:
      PrintTensor_16(tensor->data, tensorSize, output_file, true);
      break;
    case DataType_DT_UINT32:
      PrintTensor_U32(tensor->data, tensorSize, output_file, true);
      break;
    case DataType_DT_INT64:
      PrintTensor_64(tensor->data, tensorSize, output_file, true);
      break;
    case DataType_DT_UINT16:
      PrintTensor_U16(tensor->data, tensorSize, output_file, true);
      break;
    default:
      printf("data type is not supported.\n\n\n");
  }
}

void SaveOutputTensors(MicroTensor *tensor, FILE *output_file) {
  if (output_file == NULL) {
    printf("have no output file path, do not save to file~");
    return;
  }
  for (int i = 0; i < tensor->ndim; ++i) {
    fprintf(output_file, "%u, ", tensor->dim[i]);
  }
  fprintf(output_file, "\n");

  unsigned int tensorSize = GetTensorElementSize(tensor);
  switch ((enum DataType)tensor->type) {
    case DataType_DT_FLOAT:
      PrintTensor_fp(tensor->data, tensorSize, output_file, false);
      break;
    case DataType_DT_FLOAT16:
      PrintTensor_fp(tensor->data, tensorSize, output_file, false);
      break;
    case DataType_DT_INT8:
      PrintTensor_8(tensor->data, tensorSize, output_file, false);
      break;
    case DataType_DT_INT32:
      PrintTensor_32(tensor->data, tensorSize, output_file, false);
      break;
    case DataType_DT_UINT8:
      PrintTensor_U8(tensor->data, tensorSize, output_file, false);
      break;
    case DataType_DT_INT16:
      PrintTensor_16(tensor->data, tensorSize, output_file, false);
      break;
    case DataType_DT_UINT32:
      PrintTensor_U32(tensor->data, tensorSize, output_file, false);
      break;
    case DataType_DT_INT64:
      PrintTensor_64(tensor->data, tensorSize, output_file, false);
      break;
    case DataType_DT_UINT16:
      PrintTensor_U16(tensor->data, tensorSize, output_file, false);
      break;
    default:
      fprintf(output_file, "data type is not supported.\n\n\n");
  }
  (void)fflush(output_file);
}

uint64_t GetTimeUs(void) {
  const int USEC = 1000000;
  const int MSEC = 1000;
  struct timespec ts = {0, 0};
  if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) {
    return 0;
  }
  uint64_t retval = (uint64_t)((ts.tv_sec * USEC) + (ts.tv_nsec / MSEC));
  return retval;
}
