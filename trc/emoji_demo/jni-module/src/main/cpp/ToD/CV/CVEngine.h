/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2020-2020. All rights reserved.
 */

#ifndef TOD_CV_CVENGINE_H
#define TOD_CV_CVENGINE_H

#include <vector>

#include "Algorithms/Brisque.h"
#include "CV/ImageToolsIfc.h"
#include "Core/Common.h"
#include "Core/Conf.h"
#include "securec/include/securec.h"

const int CVENGINE_EXIF_ORIENTATION_0_DEG           = 1;
const int CVENGINE_EXIF_ORIENTATION_0_DEG_MIRROR    = 2;
const int CVENGINE_EXIF_ORIENTATION_180_DEG         = 3;
const int CVENGINE_EXIF_ORIENTATION_180_DEG_MIRROR  = 4;
const int CVENGINE_EXIF_ORIENTATION_90_DEG_MIRROR   = 5;
const int CVENGINE_EXIF_ORIENTATION_90_DEG          = 6;
const int CVENGINE_EXIF_ORIENTATION_270_DEG_MIRROR  = 7;
const int CVENGINE_EXIF_ORIENTATION_270_DEG         = 8;
const int NUM_OF_RGB_CHANNELS                       = 3;

class ImageSize {
public:
    ImageSize(int width, int height, int channels = 3, int orientation = 0)
        : imgWidth(width), imgHeight(height), imgChannels(channels),
        imgIsRgb((NUM_OF_RGB_CHANNELS == channels)), imgOrientation(orientation)
    {
    }

    ~ImageSize() {}

    int Width() const
    {
        return imgWidth;
    }

    int Height() const
    {
        return imgHeight;
    }

    int Channels() const
    {
        return imgChannels;
    }

    int IsRgb() const
    {
        return imgIsRgb;
    }

    int Orientation() const
    {
        return imgOrientation;
    }

private:
    int imgWidth;
    int imgHeight;
    int imgChannels;
    bool imgIsRgb;
    int imgOrientation;
};

class CVEngine {
    std::unique_ptr<Brisque> brisqueModel = nullptr;

public:
    CVEngine();
    CVEngine(const CVEngine& cvEngine);
    CVEngine& operator=(const CVEngine& cvEngine);
    ~CVEngine();

    float* FaceCrop(const uint8_t* image, ImageSize srcImage, const float srcPoints[][2],
                           int croppedW, int croppedH) const;  // input/output float HWC image

    static void UpdateOrientationAfineMat(ImageSize srcImage, int *rotationDstWidth, int *rotationDstHeight,
                                          float (*varM)[2][3]);

    static float* ResizePreserveARWithFiller(const uint8_t* image, ImageSize srcImageSize, ImageSize dstImageSize,
                                             float (*ratioShiftWShiftH)[3], float (*invM)[2][3]);

    float ImageQuality(const float* image, int srcWidth, int srcHeight,
                       bool isRgb) const;  // input float HWC image

    static void ApplyAffineMatrix(float& x, float& y, const float m[2][3])
    {
        // number 0, 1, 2 are the index of MATRIX m.
        float newX = x * m[0][0] + y * m[0][1] + m[0][2];
        float newY = x * m[1][0] + y * m[1][1] + m[1][2];
        x = newX;
        y = newY;
    }

    template<typename T>
    static std::vector<float> NormalizeImage(T* inImage, const float divideBy, std::vector<float> mean,
                                             std::vector<float> STD, ImageSize srcImageSize)
    {
        int channelSize = srcImageSize.Width() * srcImageSize.Height();
        int c = srcImageSize.Channels();
        std::vector<float> normalizedImage(channelSize * c);
        for (int i = 0; i < channelSize; i++) {
            normalizedImage[c * i + 0] = (((static_cast<float>((inImage[c * i + 0])) / divideBy) - mean[0]) / STD[0]);
            normalizedImage[c * i + 1] = (((static_cast<float>((inImage[c * i + 1])) / divideBy) - mean[1]) / STD[1]);
            normalizedImage[c * i + 2] = (((static_cast<float>((inImage[c * i + 2])) / divideBy) - mean[2]) / STD[2]);
        }
        return normalizedImage;
    }

private:
    static float* ResizeImage(const uint8_t* image, ImageSize srcImage, ImageSize dstImage,
        imageToolsFloatImage_t* imageIn, imageToolsFloatImage_t* imageOut);
};

#endif  // TOD_CV_CVENGINE_H
