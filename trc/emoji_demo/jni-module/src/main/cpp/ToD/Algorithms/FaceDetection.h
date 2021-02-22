/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2020-2020. All rights reserved.
 */

#ifndef TOD_ALGORITHMS_FACEDETECTION_H
#define TOD_ALGORITHMS_FACEDETECTION_H

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <memory>
#include <numeric>
#include <regex>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include <include/lite_session.h>

#include "CV/CVEngine.h"
#include "Core/ImageItem.h"
#include "Core/ToDGenericValue.h"
#include "ToDAlgorithm.h"

static const int FD_NUM_OF_BOUNDINGBOX = 4;
static const int FD_NUM_OF_LANDMARKS = 10;
static const int FD_RESIZE_WIDTH = 1280;
static const int FD_RESIZE_HEIGHT = 732;
static const float FD_DENOMINATOR = 1.0f;
static const std::vector<float> FD_MEAN = {104, 117, 123};
static const std::vector<float> FD_STD = {1.0, 1.0, 1.0};
static const float NMS_THRESHOLD = 0.4f;
static const float CONFIDENCE_THRESHOLD = 0.75f;
static const int MAX_LANDMARKS = 5;
static const int FACE_ALIGNEMNT_CROP_WIDTH = 112;
static const int FACE_ALIGNEMNT_CROP_HEIGHT = 112;
static const int MIN_PIXELS = 10;
static const int NETWORK_OUTPUT_SIZE = 38640;

struct Detections {
    int count;
    float* bboxes;
    float* scores;
    float* landmarks;
    Detections () : count(0), bboxes(nullptr), scores(nullptr),  landmarks(nullptr) {}
};

class FaceDetection : public ToDAlgorithm {
public:
    explicit FaceDetection(ToDConf *inConf);
    ~FaceDetection() override = default;
    ToDResults* EvalLoop(std::string folder, std::string filename) override;

    void TrainLoop(std::string folder, std::string filename) override
    {
        // Do nothing
    }

    ToDResults* Calc(std::string folder, std::string filename) override
    {
        // Do nothing
        return nullptr;
    }

private:
    Detections DecodeRetinanet(const float *loc, const float *conf, const float *landms, const float *priors);
    void RetinanetDecodeBoxes(const Detections &detections, const float *loc, const float *conf,
        const float *landms, const float *priors);
    void QuicksortIndexByList(int ixs[], const float list[], const int low, const int high);
    static void NMSPermuteInplace(const Detections &detections, std::vector<int> &order);
    void NMSFilter(Detections &detections, std::vector<int> &order);

    bool PostProcessingImage(std::map<std::string, std::unique_ptr<ValueBase>>& imgParams,
                             std::string imgFilename, std::string& faceFileName, float& quality);

    static float* CreatePriors(int imgH, int imgW);

    std::unique_ptr<MindDataAdapter>
    InitMDAdapter(const std::string &folder, const std::string &filename, int &maxImages);

    bool CheckMDErrors(MDRow *row, int success, std::string basicString);

    Detections RunNewFile(mindspore::session::LiteSession* session, const MDRow &row, float* priors,
                            float (*ratioShiftWShiftH)[3], float (*invM)[2][3]);

    void PreProcessing(const MDRow &row, float **pResizedImage,
        std::vector<float> *resizedImageWithNormalization, float (*ratioShiftWShiftH)[3],
        float (*invM)[2][3]);

    void RunModel(mindspore::session::LiteSession *session, const std::vector<float> &resizedImageWithNormalization,
                  float **loc, float **conf, float **landms);

    void HandlePreviouslyDetectedFile(MDRow &row, std::list<std::unique_ptr<ImageItem>>& frDetectionItemList);

    void HandleBoundingBoxes(const Detections& det, MDRow &row,
                             std::list<std::unique_ptr<ImageItem>>& frDetectionItemList,
                             const float (&ratioShiftWShiftH)[3], float (&invM)[2][3]);

    bool CheckBoundingBoxesThreshold(const Detections& det, const float (&ratioShiftWShiftH)[3], int bbIdx,
                                     int* lowConfidenceImages, int* skippingMinPixels);

    void UpdateBoundingBox(const Detections& det, std::vector<float>& boundingBoxes,
                           std::vector<float>& boundingBoxesAggregate, int bbIdx,
                           const float (&ratioShiftWShiftH)[3]);

    void UpdateLandmarks(const Detections& det, std::vector<float>& landmarks,
                            std::vector<float>& landmarksAggregate, int bbIdx, const float (&invM)[2][3]);

    void FreeMemory(const Detections& det);
};

#endif  // TOD_ALGORITHMS_FACEDETECTION_H
