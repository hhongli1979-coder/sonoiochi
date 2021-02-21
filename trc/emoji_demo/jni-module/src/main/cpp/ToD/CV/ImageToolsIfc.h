/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2020-2020. All rights reserved.
 */

#ifndef TOD_CV_IMAGETOOLSIFC_H_
#define TOD_CV_IMAGETOOLSIFC_H_

#include <stdbool.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct imageToolsFloatImage {
    int w;
    int h;
    int stride;
    int dataType;
    void* image_buff;
} imageToolsFloatImage_t;

#define IM_TOOL_DATA_TYPE_FLOAT (1)
#define IM_TOOL_DATA_TYPE_UINT8 (2)

#define IM_TOOL_RETURN_STATUS_SUCCESS (0)
#define IM_TOOL_RETURN_STATUS_INVALID_INPUT (1)

void ImageToolsInit();

int ImageWarpAffineHWC(imageToolsFloatImage_t image, imageToolsFloatImage_t warped_image, float M[2][3], bool bIsMInv);

void InvAffine2x3(float M[2][3], float invM[][3]);

void SimilarityTransform(int n, const float src_points[][2], float ref_points[][2], float M[][3]);

#ifdef __cplusplus
}
#endif

#endif  // TOD_CV_IMAGETOOLSIFC_H_
