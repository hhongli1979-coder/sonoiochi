/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2020-2020. All rights reserved.
 */

#include "ImageTools.h"
#include "securec/include/securec.h"

#ifdef IMAGE_TOOLS_NEON
#include <arm_neon.h>
#endif

#include <stdio.h>
void ImageToolsInit()
{
    ImageResizeInit();
}

void InvAffine2x3(float M[2][3], float invM[][3])
{
    float inv_det = M[0][0] * M[1][1] - M[1][0] * M[0][1];
    invM[1][1] = M[0][0] / inv_det;
    invM[0][1] = -M[0][1] / inv_det;
    invM[1][0] = -M[1][0] / inv_det;
    invM[0][0] = M[1][1] / inv_det;
    invM[0][2] = (M[0][1] * M[1][2] - M[1][1] * M[0][2]) / inv_det;
    invM[1][2] = -(M[0][0] * M[1][2] - M[1][0] * M[0][2]) / inv_det;
}

void SimilarityTransform(int n, const float src_points[][2], float ref_points[][2], float M[][3])
{
    float vxt = 0;
    float vyt = 0;
    float Uxt = 0;
    float Uyt = 0;
    float Uxvyt = 0;
    float Uyvxt = 0;
    float Uxvxt = 0;
    float Uyvyt = 0;
    for (int idx = 0; idx < n; idx++) {
        vxt += src_points[idx][0];
        vyt += src_points[idx][1];
        Uxt += ref_points[idx][0];
        Uyt += ref_points[idx][1];
        Uxvxt += ref_points[idx][0] * src_points[idx][0];
        Uyvyt += ref_points[idx][1] * src_points[idx][1];
        Uxvyt += ref_points[idx][0] * src_points[idx][1];
        Uyvxt += ref_points[idx][1] * src_points[idx][0];
    }

    float C1 = (Uxt * vyt - vxt * Uyt) / n - (Uxvyt - Uyvxt);
    float C2 = Uxvxt + Uyvyt - (Uxt * vxt + vyt * Uyt) / n;
    float theta = atan2f(C1, C2);

    float cos_theta = cosf(theta);
    float sin_theta = sinf(theta);
    float E1 = 0;
    float E3 = 0;
    for (int idx = 0; idx < n; idx++) {
        E1 += ref_points[idx][0] * (src_points[idx][0] * cos_theta - src_points[idx][1] * sin_theta)
              + ref_points[idx][1] * (src_points[idx][0] * sin_theta + src_points[idx][1] * cos_theta);
        E3 += src_points[idx][0] * src_points[idx][0] + src_points[idx][1] * src_points[idx][1];
    }
    float E2 = (Uxt * (vxt * cos_theta - vyt * sin_theta) + Uyt * (vxt * sin_theta + vyt * cos_theta)) / n;
    float E4 = (vxt * vxt + vyt * vyt) / n;
    float c = (E1 - E2) / (E3 - E4);

    M[0][0] = c * cos_theta;
    M[0][1] = -c * sin_theta;
    M[1][0] = c * sin_theta;
    M[1][1] = c * cos_theta;
    M[0][2] = (Uxt - (M[0][0] * vxt + M[0][1] * vyt)) / n;
    M[1][2] = (Uyt - (M[1][0] * vxt + M[1][1] * vyt)) / n;
}

static float* CalDst(float* dst, float v1, float v2, float v3)
{
    *dst++ = v1;
    *dst++ = v2;
    *dst++ = v3;
    return dst;
}

static void ImageWarpAffineHWCFloat(imageToolsFloatImage_t image, imageToolsFloatImage_t warped_image, float invM[2][3])
{
    // 3 is r, g, b
    warped_image.stride *= 3;
    image.stride *= 3;

    float* warped_image_buff = (float*)warped_image.image_buff;

    float* image_buff = (float*)image.image_buff;
    for (int y0 = 0; y0 < warped_image.h; y0++) {
        // Init pointers to start of rows
        float* dst = warped_image_buff + y0 * warped_image.stride;

        for (int x0 = 0; x0 < warped_image.w; x0++) {
            // number 0, 1, 2 is the index of MATRIX 'invM'
            float fPosx = ((float)x0 * invM[0][0]) + ((float)y0 * invM[0][1]) + invM[0][2];
            float fPosy = ((float)x0 * invM[1][0]) + ((float)y0 * invM[1][1]) + invM[1][2];
            int iPosy = (int)(fPosy + 2) - 2;  // for floor like result until -2.
            int iPosx = (int)(fPosx + 2) - 2;  // for floor like result until -2.
            if ((iPosx < -1) || (iPosx >= image.w) || (iPosy < -1) || (iPosy >= image.h)) {
                dst = CalDst(dst, 0.0f, 0.0f, 0.0f);
                continue;
            }
            float fRsiduy = fPosy - iPosy;
            float fRsidux = fPosx - iPosx;
            float fOut0 = 0;
            float fOut1 = 0;
            float fOut2 = 0;
            float* fTopeLeft = image_buff + iPosy * image.stride + iPosx * 3;
            float fCoeff = 1 - fRsidux - fRsiduy + fRsidux * fRsiduy;
            if ((iPosx >= 0) && (iPosy >= 0)) {
                // number 0, 1, 2 is the index of MATRIX 'fTopeLeft'
                fOut0 += fCoeff * fTopeLeft[0];
                fOut1 += fCoeff * fTopeLeft[1];
                fOut2 += fCoeff * fTopeLeft[2];
            }
            float fSum = fCoeff;
            fCoeff = fRsiduy - fRsidux * fRsiduy;
            if ((iPosx >= 0) && (iPosy < image.h - 1)) {
                // Image channel G and B could be accessed by adding number of 1, 2
                fOut0 += fCoeff * fTopeLeft[image.stride];
                fOut1 += fCoeff * fTopeLeft[image.stride + 1];
                fOut2 += fCoeff * fTopeLeft[image.stride + 2];
            }
            fSum += fCoeff;
            fCoeff = fRsidux - fRsidux * fRsiduy;
            if ((iPosx < image.w - 1) && (iPosy >= 0)) {
                // Image channel G and B could be accessed by adding number of 1, 2
                fOut0 += fCoeff * fTopeLeft[3];
                fOut1 += fCoeff * fTopeLeft[3 + 1];
                fOut2 += fCoeff * fTopeLeft[3 + 2];
            }
            fSum += fCoeff;
            if ((iPosx < image.w - 1) && (iPosy < image.h - 1)) {
                // Image channel G and B could be accessed by adding number of 1, 2
                fOut0 += (1 - fSum) * fTopeLeft[image.stride + 3];
                fOut1 += (1 - fSum) * fTopeLeft[image.stride + 3 + 1];
                fOut2 += (1 - fSum) * fTopeLeft[image.stride + 3 + 2];
            }
            dst = CalDst(dst, fOut0, fOut1, fOut2);
        }
    }
}

static void ImageWarpAffineHWCUint8(imageToolsFloatImage_t image, imageToolsFloatImage_t warped_image, float invM[2][3])
{
    // 3 is r, g, b
    warped_image.stride *= 3;
    image.stride *= 3;
    float* warped_image_buff = (float*)warped_image.image_buff;

    uint8_t* image_buff = (uint8_t*)image.image_buff;
    for (int y0 = 0; y0 < warped_image.h; y0++) {
        // Init pointers to start of rows
        float* dst = warped_image_buff + y0 * warped_image.stride;

        for (int x0 = 0; x0 < warped_image.w; x0++) {
            float fPosx = ((float)x0 * invM[0][0]) + ((float)y0 * invM[0][1]) + invM[0][2];
            float fPosy = ((float)x0 * invM[1][0]) + ((float)y0 * invM[1][1]) + invM[1][2];

            int iPosy = (int)(fPosy + 2) - 2;  // for floor like result until -2.
            int iPosx = (int)(fPosx + 2) - 2;  // for floor like result until -2.
            if ((iPosx < -1) || (iPosx >= image.w) || (iPosy < -1) || (iPosy >= image.h)) {
                dst = CalDst(dst, 0.0f, 0.0f, 0.0f);
                continue;
            }
            float fRsiduy = fPosy - iPosy;
            float fRsidux = fPosx - iPosx;
            float fOut0 = 0;
            float fOut1 = 0;
            float fOut2 = 0;
            uint8_t* uiTopeLeft = image_buff + iPosy * image.stride + iPosx * 3;
            float fCoeff = 1 - fRsidux - fRsiduy + fRsidux * fRsiduy;
            if ((iPosx >= 0) && (iPosy >= 0)) {
                // number 0, 1, 2 is the index of MATRIX round.
                fOut0 += fCoeff * (float)uiTopeLeft[0];
                fOut1 += fCoeff * (float)uiTopeLeft[1];
                fOut2 += fCoeff * (float)uiTopeLeft[2];
            }
            float fSum = fCoeff;
            fCoeff = fRsiduy - fRsidux * fRsiduy;
            if ((iPosx >= 0) && (iPosy < image.h - 1)) {
                fOut0 += fCoeff * (float)uiTopeLeft[image.stride];
                fOut1 += fCoeff * (float)uiTopeLeft[image.stride + 1];
                fOut2 += fCoeff * (float)uiTopeLeft[image.stride + 2];
            }
            fSum += fCoeff;
            fCoeff = fRsidux - fRsidux * fRsiduy;
            if ((iPosx < image.w - 1) && (iPosy >= 0)) {
                fOut0 += fCoeff * (float)uiTopeLeft[3];
                fOut1 += fCoeff * (float)uiTopeLeft[3 + 1];
                fOut2 += fCoeff * (float)uiTopeLeft[3 + 2];
            }
            fSum += fCoeff;
            if ((iPosx < image.w - 1) && (iPosy < image.h - 1)) {
                fOut0 += (1 - fSum) * (float)uiTopeLeft[image.stride + 3];
                fOut1 += (1 - fSum) * (float)uiTopeLeft[image.stride + 3 + 1];
                fOut2 += (1 - fSum) * (float)uiTopeLeft[image.stride + 3 + 2];
            }
            dst = CalDst(dst, fOut0, fOut1, fOut2);
        }
    }
}

int ImageWarpAffineHWC(imageToolsFloatImage_t image, imageToolsFloatImage_t warped_image, float M[2][3], bool bIsMInv)
{
    if ((IM_TOOL_DATA_TYPE_FLOAT != warped_image.dataType)
        || ((IM_TOOL_DATA_TYPE_FLOAT != image.dataType) && (IM_TOOL_DATA_TYPE_UINT8 != image.dataType))) {
        return IM_TOOL_RETURN_STATUS_INVALID_INPUT;
    }
    float invM[2][3];
    if (bIsMInv) {
        for (int iy = 0; iy < 2; iy++) {
            for (int ix = 0; ix < 3; ix++) {
                invM[iy][ix] = M[iy][ix];
            }
        }
    } else {
        InvAffine2x3(M, invM);
    }

    if (IM_TOOL_DATA_TYPE_FLOAT == image.dataType) {
        ImageWarpAffineHWCFloat(image, warped_image, invM);
    } else {
        ImageWarpAffineHWCUint8(image, warped_image, invM);
    }
    return IM_TOOL_RETURN_STATUS_SUCCESS;
}

void ImageResizeInit()
{
    const double dFIX_ONE = (1 << FIX_PRECISION);
    const int16_t FIX_ONE = (1 << FIX_PRECISION);
    const double dSCALE = 1.0 / FILTER_SCALE;

    int16_t* filter = NULL;
    for (int delta_y = 0; delta_y < FILTER_LUT_1D_SIZE; delta_y++) {
        double ddelta_y = delta_y * dSCALE;
        for (int delta_x = 0; delta_x < FILTER_LUT_1D_SIZE; delta_x++) {
            double ddelta_x = delta_x * dSCALE;
            filter = &blinLUT[delta_y][delta_x][0];
            // number 0, 1, 2 is the index of MATRIX round.
            filter[0] = (int16_t)round((1 - ddelta_x) * (1 - ddelta_y) * dFIX_ONE);
            filter[1] = (int16_t)round((1 - ddelta_y) * ddelta_x * dFIX_ONE);
            filter[2] = (int16_t)round(ddelta_y * (1 - ddelta_x) * dFIX_ONE);
            filter[3] = FIX_ONE - (filter[0] + filter[1] + filter[2]);
        }
    }
}
