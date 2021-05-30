/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2020-2020. All rights reserved.
 */

#ifndef TOD_CV_IMAGETOOLS_H_
#define TOD_CV_IMAGETOOLS_H_

#include "ImageToolsIfc.h"
// Add memcpy in platform
#ifdef SENSORHUB
#include "SysApi.h"
#endif

#include <math.h>
#include <stdlib.h>
#include <string.h>

#ifdef __cplusplus
extern "C" {
#endif

// system specific
#ifndef INLINE
#ifdef _WIN32
#define INLINE __inline
#else
#define INLINE static inline
#endif
#endif

#ifndef MAX
#define MAX(a, b) ((a) > (b) ? (a) : (b))
#endif

#ifndef MIN
#define MIN(a, b) ((a) > (b) ? (b) : (a))
#endif

#define YUV_jpeg
#ifdef YUV_jpeg
#define MAX_Y (255)
#define MAX_UV (255)
#define MIN_YUV (0)
#else  // YUV MPEG
#define MAX_Y (235)
#define MAX_UV (240)
#define MIN_YUV (16)
#endif

// for the BiLine Filter
#define FIX_PRECISION (14)
#define FILTER_SCALE (31)
#define FILTER_LUT_1D_SIZE (FILTER_SCALE + 1)
#define FILTER_NTAPS (4)

/* LUT for the Fast bilin resizer */
static int16_t blinLUT[FILTER_LUT_1D_SIZE][FILTER_LUT_1D_SIZE][FILTER_NTAPS];

/* Fast Bilin resizer init */
/**
 * Image resize init
 * build LUT
 *
 */
void ImageResizeInit();
static void ImageWarpAffineHWCUint8(imageToolsFloatImage_t image, imageToolsFloatImage_t warped_image,
                                    float invM[2][3]);

#ifdef __cplusplus
}
#endif

#endif  // TOD_CV_IMAGETOOLS_H_
