/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2020-2020. All rights reserved.
 */

#include "CVEngine.h"

CVEngine::CVEngine()
{
    ImageToolsInit();
    brisqueModel = std::make_unique<Brisque>(Conf::GetInstance().GetInternalStoragePath() + "/Models/brisque_svm.txt");
    if (brisqueModel == nullptr) {
        __android_log_print(ANDROID_LOG_ERROR, TAG, "ERROR: Brisque could not allocated!!!!");
    }
}

CVEngine::CVEngine(const CVEngine& cvEngine)
{
    *this = cvEngine;
}

CVEngine& CVEngine::operator=(const CVEngine& cvEngine)
{
    ImageToolsInit();
    brisqueModel = std::make_unique<Brisque>(Conf::GetInstance().GetInternalStoragePath() + "/Models/brisque_svm.txt");
    if (brisqueModel == nullptr) {
        __android_log_print(ANDROID_LOG_ERROR, TAG, "ERROR: Brisque could not allocated!!!!");
    }
    *brisqueModel = *(cvEngine.brisqueModel);
}

CVEngine::~CVEngine() {}

void CVEngine::UpdateOrientationAfineMat(ImageSize srcImage, int *rotationDstWidth, int *rotationDstHeight,
                                         float (*varM)[2][3])
{
    int srcOrientation = srcImage.Orientation();
    if (CVENGINE_EXIF_ORIENTATION_0_DEG_MIRROR == srcOrientation) {
        (*varM)[0][0] *= -1;
        (*varM)[0][2] += *rotationDstWidth - 1;
    } else if ((CVENGINE_EXIF_ORIENTATION_180_DEG == srcOrientation) ||
        (CVENGINE_EXIF_ORIENTATION_180_DEG_MIRROR == srcOrientation)) {
        // 0, 1, 2 is the matrix index of varM
        (*varM)[0][0] = -1;
        (*varM)[0][1] = 0;
        (*varM)[0][2] = *rotationDstWidth - 1;
        (*varM)[1][0] = 0;
        (*varM)[1][1] = -1;
        (*varM)[1][2] = *rotationDstWidth - 1;
        if (CVENGINE_EXIF_ORIENTATION_180_DEG_MIRROR == srcOrientation) { /* with (*varM)irror */
            (*varM)[0][0] *= -1;
            (*varM)[0][2] -= *rotationDstWidth - 1;
        }
    } else if ((CVENGINE_EXIF_ORIENTATION_90_DEG_MIRROR == srcOrientation) ||
        (CVENGINE_EXIF_ORIENTATION_90_DEG == srcOrientation)) { /* 90 Deg rotation */
        *rotationDstWidth = srcImage.Height();
        *rotationDstHeight = srcImage.Width();
        (*varM)[0][0] = 0;
        (*varM)[0][1] = -1;
        (*varM)[0][2] = *rotationDstWidth - 1;
        (*varM)[1][0] = 1;
        (*varM)[1][1] = 0;
        (*varM)[1][2] = 0;
        if (CVENGINE_EXIF_ORIENTATION_90_DEG_MIRROR == srcOrientation) { /* with Mirror */
            (*varM)[0][1] *= -1;
            (*varM)[0][2] -= *rotationDstWidth - 1;
        }
    } else if ((CVENGINE_EXIF_ORIENTATION_270_DEG_MIRROR == srcOrientation) ||
        (CVENGINE_EXIF_ORIENTATION_270_DEG == srcOrientation)) { /* 270 Deg rotation */
        *rotationDstWidth = srcImage.Height();
        *rotationDstHeight = srcImage.Width();
        (*varM)[0][0] = 0;
        (*varM)[0][1] = 1;
        (*varM)[0][2] = 0;
        (*varM)[1][0] = -1;
        (*varM)[1][1] = 0;
        (*varM)[1][2] = *rotationDstWidth - 1;
        if (CVENGINE_EXIF_ORIENTATION_270_DEG_MIRROR == srcOrientation) { /* with Mirror */
            (*varM)[0][1] *= -1;
            (*varM)[0][2] += *rotationDstWidth - 1;
        }
    }
}

float* CVEngine::ResizeImage(const uint8_t* image, ImageSize srcImage, ImageSize dstImage,
    imageToolsFloatImage_t* imageIn, imageToolsFloatImage_t* imageOut)
{
    unsigned int numOfChannels = 3;
    unsigned int maxChannel = srcImage.IsRgb() ? numOfChannels : 1;
    auto pResizedImage = std::make_unique<float []>(dstImage.Width() * dstImage.Height() * maxChannel);
    unsigned int imageResize = dstImage.Width() * dstImage.Height() * maxChannel * sizeof(float);
    memset_s(pResizedImage.get(), imageResize, 0, imageResize);
    imageIn->image_buff = (void *) image;
    imageIn->h = srcImage.Height();
    imageIn->w = srcImage.Width();
    imageIn->stride = srcImage.Width();
    imageIn->dataType = IM_TOOL_DATA_TYPE_UINT8;

    imageOut->image_buff = pResizedImage.get();
    imageOut->h = dstImage.Height();
    imageOut->w = dstImage.Width();
    imageOut->stride = dstImage.Width();
    imageOut->dataType = IM_TOOL_DATA_TYPE_FLOAT;
    return pResizedImage.release();
}

float* CVEngine::ResizePreserveARWithFiller(const uint8_t* image, ImageSize srcImage, ImageSize dstImage,
                                            float (*ratioShiftWShiftH)[3], float (*invM)[2][3])
{
    /* Fix orientation */
    float varM[2][3] = {{1.0, 0, 0}, {0, 1.0, 0}};
    float divisor = 2.0;
    int rotationDstWidth = srcImage.Width();
    int rotationDstHeight = srcImage.Height();
    if (srcImage.Orientation() > CVENGINE_EXIF_ORIENTATION_0_DEG) {
        UpdateOrientationAfineMat(srcImage, &rotationDstWidth, &rotationDstHeight, &varM);
    }
    /* Resize after orientation fix */
    float srcAR = static_cast<float>(rotationDstWidth) / static_cast<float>(rotationDstHeight);
    float dstAR = static_cast<float>(dstImage.Width()) / static_cast<float>(dstImage.Height());
    auto dstActiveWidth = static_cast<float>(dstImage.Width());
    auto dstActiveHeight = static_cast<float>(dstImage.Height());
    float ratio, shiftW, shiftH;
    if (srcAR < dstAR) {
        ratio = static_cast<float>(dstImage.Height()) / static_cast<float>(rotationDstHeight);
        dstActiveWidth = static_cast<float>(rotationDstWidth) * ratio;
    } else {
        ratio = static_cast<float>(dstImage.Width()) / static_cast<float>(rotationDstWidth);
        dstActiveHeight = static_cast<float>(rotationDstHeight) * ratio;
    }
    shiftW = (static_cast<float>(dstImage.Width()) - dstActiveWidth) / divisor;
    shiftH = (static_cast<float>(dstImage.Height()) - dstActiveHeight) / divisor;
    for (auto& iy : varM) {
        for (float& ix : iy) {
            ix *= ratio;
        }
    }
    varM[0][2] += shiftW;
    varM[1][2] += shiftH;

    /* Resize and shift by affine transform  */
    imageToolsFloatImage_t imageIn, imageOut;
    auto* pResizedImage = ResizeImage(image, srcImage, dstImage, &imageIn, &imageOut);
    InvAffine2x3(varM, *invM);
    int retVal = ImageWarpAffineHWC(imageIn, imageOut, *invM, true);
    // 0, 1, 2 is the index of corresponding elem in ratioShiftWShiftH
    (*ratioShiftWShiftH)[0] = ratio;
    (*ratioShiftWShiftH)[1] = shiftW;
    (*ratioShiftWShiftH)[2] = shiftH;
    return pResizedImage;
}

float* CVEngine::FaceCrop(const uint8_t* image, ImageSize srcImage, const float srcPoints[5][2],
    int croppedW, int croppedH) const
{
    static float refPoints[5][2] = {
        {38.294598, 51.6963}, {73.5318, 51.5014}, {56.0252, 71.7366}, {41.5493, 92.3655}, {70.7299, 92.2041}
    };

    __android_log_print(ANDROID_LOG_DEBUG, TAG, "Pre crop, image discarded croppedH %d, croppedW %d", croppedH,
                        croppedW);

    /* Calc similarity transform */
    float varM[2][3];
    int varN = 5;
    SimilarityTransform(varN, srcPoints, refPoints, varM);
    /* Crop face by affine transform  */
    unsigned int numOfChannels = 3;
    unsigned int maxChannel = srcImage.IsRgb() ? numOfChannels : 1;
    auto pCroppedImage = std::make_unique<float []>(croppedW * croppedH * maxChannel);

    imageToolsFloatImage_t imageIn, imageOut;
    imageIn.image_buff = (void *) image;
    imageIn.h = srcImage.Height();
    imageIn.w = srcImage.Width();
    imageIn.stride = srcImage.Width();
    imageIn.dataType = IM_TOOL_DATA_TYPE_UINT8;

    imageOut.image_buff = pCroppedImage.get();
    imageOut.h = croppedH;
    imageOut.w = croppedW;
    imageOut.stride = croppedW;
    imageOut.dataType = IM_TOOL_DATA_TYPE_FLOAT;
    __android_log_print(ANDROID_LOG_DEBUG, TAG, "Face Crop pre warpAffine, image out %d, W %d, stride %d ", imageOut.h,
                        imageOut.w, imageOut.stride);
    __android_log_print(ANDROID_LOG_DEBUG, TAG, "Face Crop Pre warpAffine, image in %d, W %d, stride %d ", imageIn.h,
                        imageIn.w, imageIn.stride);
    __android_log_print(ANDROID_LOG_DEBUG, TAG, "Face Crop Pre warpAffine, varM=[[%f,%f,%f],[%f,%f,%f]]",
                        varM[0][0], varM[0][1], varM[0][2], varM[1][0], varM[1][1], varM[1][2]);
    int retVal = ImageWarpAffineHWC(imageIn, imageOut, varM, false);
    __android_log_print(ANDROID_LOG_DEBUG, TAG, "post warpAffine");

    return pCroppedImage.release();
}

float CVEngine::ImageQuality(const float* image, int width, int height, bool isRgb) const
{
    float score = -1;
    unsigned int numOfChannel = 3;
    if (isRgb) {
        score = brisqueModel->Calculate(image, height, width, numOfChannel);
    }
    return score;
}
