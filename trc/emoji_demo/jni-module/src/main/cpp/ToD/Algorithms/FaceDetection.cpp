/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2020-2020. All rights reserved.
 */

#include "Core/Common.h"
#include "Core/MSLiteAdapter.h"
#include "Core/Statistics.h"
#include "Core/ToDAPI.h"

FaceDetection::FaceDetection(ToDConf *inConf) : ToDAlgorithm(inConf)
{
    auto& params = mConf->params;
    if (mConf->params.empty()) {
        __android_log_print(ANDROID_LOG_ERROR, TAG, "FaceDetection - mConf->params is empty, return");
        return;
    }
    if (params.find("modelPath") == params.end()) {
        __android_log_print(ANDROID_LOG_ERROR, TAG, "Error in FaceDetection - Model path was not found,  Exiting.");
        return;
    }

    if (params.find("modelOutputTensorNames") == params.end()) {
        __android_log_print(ANDROID_LOG_ERROR, TAG,
            "Error in FaceDetection - Model Output Tensor Names were not found,  Exiting.");
        return;
    }

    params["resizeWidth"] = std::make_unique<ToDGenericValue<int>>(FD_RESIZE_WIDTH);
    params["resizeHeight"] = std::make_unique<ToDGenericValue<int>>(FD_RESIZE_HEIGHT);
    params["normalizeDenominator"] = std::make_unique<ToDGenericValue<float>>(FD_DENOMINATOR);
    params["normalizeMean"] = std::make_unique<ToDGenericValue<std::vector<float>>>(FD_MEAN);
    params["normalizeStd"] = std::make_unique<ToDGenericValue<std::vector<float>>>(FD_STD);
    params["nmsThreshold"] = std::make_unique<ToDGenericValue<float>>(NMS_THRESHOLD);
    params["confidenceThreshold"] = std::make_unique<ToDGenericValue<float>>(CONFIDENCE_THRESHOLD);
    params["cropWidth"] = std::make_unique<ToDGenericValue<int>>(FACE_ALIGNEMNT_CROP_WIDTH);
    params["cropHeight"] = std::make_unique<ToDGenericValue<int>>(FACE_ALIGNEMNT_CROP_HEIGHT);
}

ToDResults* FaceDetection::EvalLoop(std::string folder, std::string filename)
{
    std::map<std::string, std::list<std::unique_ptr<ImageItem>>> modelOutput;
    int maxImages;
    std::unique_ptr<MindDataAdapter> mdAdapter = InitMDAdapter(folder, filename, maxImages);
    auto& params = mConf->params;
    if (mConf->params.empty()) {
        return new ToDResults;
    }
    mindspore::session::LiteSession* session =
        MSLiteAdapter::GetInstance().CreateMsSession(GENERIC_VAL(params["modelPath"], std::string), false);

    MDRow row;
    int success = mdAdapter->GetNext(row);
    int index = 0;

    float* priors =
        CreatePriors(GENERIC_VAL(params["resizeHeight"], int), GENERIC_VAL(params["resizeWidth"], int));

    while (success >= 0 && !g_preemptiveModeFlag) {
        bool hasMDError = CheckMDErrors(&row, success, row.imageFileName);
        if (hasMDError) {
            row.updatedColumns = {"label"};
            mdAdapter->UpdateRow(&row);
            success = mdAdapter->GetNext(row);
            continue;
        }

        std::list<std::unique_ptr<ImageItem>> frDetectionItemList;

        if (row.noOfFaces == -1) {
            float ratioShiftWShiftH[3];
            float invM[2][3];
            Detections det = RunNewFile(session, row, priors, &ratioShiftWShiftH, &invM);
            if (det.count == 0) {
                __android_log_print(ANDROID_LOG_DEBUG, TAG, "No faces found %s", row.imageFileName.c_str());
                row.noOfFaces = det.count;
                row.updatedColumns = {"_noOfFaces"};
                mdAdapter->UpdateRow(&row);
                success = mdAdapter->GetNext(row);
                continue;
            }

            struct timespec c_start1 {};
            TICK(c_start1);
            HandleBoundingBoxes(det, row, (std::list<std::unique_ptr<ImageItem>> &) frDetectionItemList,
                ratioShiftWShiftH, invM);
            Statistics::GetInstance().UpdateLatency(">>> Latency FD[3] postProcessing: ", TOCK(c_start1), 1);
            FreeMemory(det);
            mdAdapter->UpdateRow(&row);
            row.image.Clear();
        } else {
            HandlePreviouslyDetectedFile(row, (std::list<std::unique_ptr<ImageItem>> &) frDetectionItemList);
        }
        modelOutput.insert(std::make_pair(row.imageFileName, std::move(frDetectionItemList)));
        __android_log_print(ANDROID_LOG_DEBUG, TAG, "File: %s (%d/%d)", row.imageFileName.c_str(), ++index, maxImages);
        success = mdAdapter->GetNext(row);
    }

    free(priors);

    MSLiteAdapter::GetInstance().Reset();  // in order to save memory
    return ToDAPI::GetResult(std::move(modelOutput), "FaceDetectionResults");
}

Detections FaceDetection::RunNewFile(mindspore::session::LiteSession* session, const MDRow &row, float* priors,
    float (*ratioShiftWShiftH)[3], float (*invM)[2][3])
{
    struct timespec c_start1 {};

    TICK(c_start1);
    float *pResizedImage = nullptr;
    std::vector<float> resizedImageWithNormalization;
    PreProcessing(row, &pResizedImage, &resizedImageWithNormalization, ratioShiftWShiftH, invM);
    Statistics::GetInstance().UpdateLatency(">>> Latency FD[0] preProcessing: ", TOCK(c_start1), 1);
    delete[] pResizedImage;


    float *loc = nullptr;
    float *conf = nullptr;
    float *landms = nullptr;
    RunModel(session, resizedImageWithNormalization, &loc, &conf, &landms);

    TICK(c_start1);
    Detections det = DecodeRetinanet(loc, conf, landms, priors);
    Statistics::GetInstance().UpdateLatency(">>> Latency FD[2]: decoding", TOCK(c_start1), 1);
    __android_log_print(ANDROID_LOG_DEBUG, TAG, "FD: %s Faces#=%d", row.imageFileName.c_str(), det.count);

    return det;
}


void FaceDetection::RunModel(mindspore::session::LiteSession *session,
    const std::vector<float> &resizedImageWithNormalization, float **loc, float **conf, float **landms)
{
    struct timespec c_start3 {};
    TICK(c_start3);
    MSLiteAdapter::GetInstance().RunMSLiteModel(session, resizedImageWithNormalization.data());
    auto& params = mConf->params;
    if (mConf->params.empty()) {
        __android_log_print(ANDROID_LOG_ERROR, TAG, "FaceDetection RunModel - mConf->params is empty, return");
        return;
    }
    std::vector<float*> output = MSLiteAdapter::GetInstance().GetMSLiteModelOutput(session,
        GENERIC_VAL(params["modelOutputTensorNames"], std::string));
    // 0, 1, 2 is the index of the corresponding element
    *loc = output.at(0);
    *conf = output.at(1);
    *landms = output.at(2);
    Statistics::GetInstance().UpdateLatency(">>> Latency FD[1]: model", TOCK(c_start3), 1);
}

void FaceDetection::PreProcessing(const MDRow &row, float **pResizedImage,
    std::vector<float> *resizedImageWithNormalization, float (*ratioShiftWShiftH)[3], float (*invM)[2][3])
{
    auto& params = mConf->params;
    if (mConf->params.empty()) {
        __android_log_print(ANDROID_LOG_ERROR, TAG, "FaceDetection PreProcessing - mConf->params is empty, return");
        return;
    }
    // 1, 2, 3 is the index of the corresponding element
    ImageSize srcImage(row.imageDimsBHWC[2], row.imageDimsBHWC[1], row.imageDimsBHWC[3],
                       row.orientation);
    ImageSize dstImage(GENERIC_VAL(params["resizeWidth"], int),
                       GENERIC_VAL(params["resizeHeight"], int));

    *pResizedImage = CVEngine::ResizePreserveARWithFiller(row.image.Data(), srcImage, dstImage, ratioShiftWShiftH,
        invM);

    if (pResizedImage != nullptr) {
        *resizedImageWithNormalization = CVEngine::NormalizeImage<float>(*pResizedImage,
            GENERIC_VAL(params["normalizeDenominator"], float),
            GENERIC_VAL(params["normalizeMean"], std::vector<float>),
            GENERIC_VAL(params["normalizeStd"], std::vector<float>), dstImage);
    }
}

std::unique_ptr<MindDataAdapter> FaceDetection::InitMDAdapter(const std::string &folder, const std::string &filename,
    int &maxImages)
{
    std::string chainDataPath = GetChainDataPath();
    maxImages = FileHelper::GetInstance().CreateDataFiles(chainDataPath, folder, filename);
    MDAlbum albumConf;
    albumConf.SetPaths(chainDataPath + "/json", chainDataPath + "/schema.json", chainDataPath + "/output");
    albumConf.SetcolumnsToRead({"image", "image_filename", "_noOfFaces", "_boundingBoxes", "_confidences",
        "_landmarks"});
    if (!filename.empty()) {
        int index = FileHelper::GetInstance().GetJsonIndex(chainDataPath, folder + "/" + filename);
        albumConf.SetIdToRead(index);
    }
    albumConf.SetMaxImageSize(Conf::GetInstance().GetMaximumImageSize() * ONE_MILION);

    return std::make_unique<MindDataAdapter>(albumConf);
}

bool FaceDetection::CheckBoundingBoxesThreshold(const Detections& det, const float (&ratioShiftWShiftH)[3],
    int bbIdx, int* lowConfidenceImages, int* skippingMinPixels)
{
    bool skip = false;
    // 0, 1, 2 is the index of the corresponding element
    float ratio = ratioShiftWShiftH[0];
    float shiftW = ratioShiftWShiftH[1];
    float shiftH = ratioShiftWShiftH[2];
    const float baseThreshold = 0.8;
    const float diffThreshold = 0.05;
    const float coff = 0.2;
    const float norm = 150.0;
    float x1 = (det.bboxes[bbIdx * FD_NUM_OF_BOUNDINGBOX + 0] - shiftW) / ratio;
    float x2 = (det.bboxes[bbIdx * FD_NUM_OF_BOUNDINGBOX + 2] - shiftW) / ratio;  // 2 is the idx offset
    float boundingBoxConfidenceThreshold = baseThreshold + coff * (1.0 - exp(-(x2 - x1) / norm));
    float diff = boundingBoxConfidenceThreshold - det.scores[bbIdx];
    if (det.scores[bbIdx] < boundingBoxConfidenceThreshold && (diff > diffThreshold)) {
        __android_log_print(ANDROID_LOG_DEBUG, TAG,
                            "Skipping because of conf=%f vs. "
                            "boundingBoxConfidenceThreshold=%f x2-x1=%f  diff=%f",
                            det.scores[bbIdx], boundingBoxConfidenceThreshold, x2 - x1, diff);
        *lowConfidenceImages += 1;
        skip = true;
    }

    float y1 = (det.bboxes[bbIdx * FD_NUM_OF_BOUNDINGBOX + 1] - shiftH) / ratio;
    float y2 = (det.bboxes[bbIdx * FD_NUM_OF_BOUNDINGBOX + 3] - shiftH) / ratio;  // 3 is the idx offset
    float diff1 = x2 - x1;
    float diff2 = y2 - y1;

    if (diff1 <= MIN_PIXELS || diff2 <= MIN_PIXELS) {
        __android_log_print(ANDROID_LOG_DEBUG, TAG, "Skipping because of small faces diffX=%f, diffY=%f",
                            diff1, diff2);
        *skippingMinPixels += 1;
        skip = true;
    }
    return skip;
}

void FaceDetection::UpdateBoundingBox(const Detections& det, std::vector<float>& boundingBoxes,
    std::vector<float>& boundingBoxesAggregate, int bbIdx, const float (&ratioShiftWShiftH)[3])
{
    // 0, 1, 2 is the index of the corresponding element
    float ratio = ratioShiftWShiftH[0];
    float shiftW = ratioShiftWShiftH[1];
    float shiftH = ratioShiftWShiftH[2];
    int step = 2;

    for (int j = 0; j < FD_NUM_OF_BOUNDINGBOX; j += step) {
        float normX = (det.bboxes[bbIdx * FD_NUM_OF_BOUNDINGBOX + j] - shiftW) / ratio;
        float normY = (det.bboxes[bbIdx * FD_NUM_OF_BOUNDINGBOX + j + 1] - shiftH) / ratio;
        boundingBoxes.push_back(normX);
        boundingBoxes.push_back(normY);
        boundingBoxesAggregate.push_back(normX);
        boundingBoxesAggregate.push_back(normY);
    }
}

void FaceDetection::UpdateLandmarks(const Detections& det, std::vector<float>& landmarks,
    std::vector<float>& landmarksAggregate, int bbIdx, const float (&invM)[2][3])
{
    int step = 2;
    for (int j = 0; j < FD_NUM_OF_LANDMARKS; j += step) {
        float normX = det.landmarks[bbIdx * FD_NUM_OF_LANDMARKS + j];
        float normY = det.landmarks[bbIdx * FD_NUM_OF_LANDMARKS + j + 1];
        CVEngine::ApplyAffineMatrix(normX, normY, invM);
        landmarks.push_back(normX);
        landmarks.push_back(normY);
        landmarksAggregate.push_back(normX);
        landmarksAggregate.push_back(normY);
    }
}

void FaceDetection::HandleBoundingBoxes(const Detections& det, MDRow &row,
    std::list<std::unique_ptr<ImageItem>>& frDetectionItemList, const float (&ratioShiftWShiftH)[3],
    float (&invM)[2][3])
{
    std::vector<float> boundingBoxesAggregate, confidencesAggregate, landmarksAggregate, qualities;
    std::vector<std::string> faceFileNames;
    int lowConfidenceImages = 0;
    int skippingMinPixels = 0;

    for (int i = 0; i < det.count; i++) {
        bool skipBoundingBox = CheckBoundingBoxesThreshold(det, ratioShiftWShiftH, i, &lowConfidenceImages,
            &skippingMinPixels);
        if (skipBoundingBox) {
            continue;
        }

        confidencesAggregate.push_back(det.scores[i]);

        std::vector<float> boundingBoxes, landmarks;
        UpdateBoundingBox(det, boundingBoxes, boundingBoxesAggregate, i, ratioShiftWShiftH);
        UpdateLandmarks(det, landmarks, landmarksAggregate, i, invM);

        std::string faceFileName;
        float quality;
        std::map<std::string, std::unique_ptr<ValueBase>> imgParams;
        imgParams["landmarks"] = std::make_unique<ToDGenericValue<std::vector<float>>>(landmarks);
        imgParams["row"] = std::make_unique<ToDGenericValue<MDRow&>>(row);
        imgParams["faceIndex"] = std::make_unique<ToDGenericValue<int>>(i);

        bool writeSuccess =
                PostProcessingImage(imgParams, row.imageFileName, faceFileName, quality);
        if (!writeSuccess) {
            __android_log_print(ANDROID_LOG_ERROR, TAG, "ERROR: CANNOT WRITE SMALL FILE TO FILE SYSTEM !");
            faceFileName = "";
            quality = -1;
        }

        faceFileNames.push_back(faceFileName);
        qualities.push_back(quality);

        std::unique_ptr<ImageItem> imgItem = std::make_unique<ImageItem>();
        imgItem->SetOriginalImageFileName(row.imageFileName);
        imgItem->SetFaceFileName(faceFileName);
        imgItem->setQuality(quality);
        imgItem->setBoundingBox(boundingBoxes);
        imgItem->setConfidence(det.scores[i]);
        imgItem->setLandmark(landmarks);
        frDetectionItemList.push_back(std::move(imgItem));
    }

    row.imageQualities = qualities;
    row.noOfFaces = det.count - lowConfidenceImages - skippingMinPixels;
    row.boundingBoxes = boundingBoxesAggregate;
    row.confidences = confidencesAggregate;
    row.landmarks = landmarksAggregate;
    row.faceFileNames = faceFileNames;
    row.updatedColumns = {
        "_noOfFaces", "_boundingBoxes", "_confidences", "_landmarks", "_faceFileNames",
        "_imageQualities"
    };
}

void FaceDetection::HandlePreviouslyDetectedFile(MDRow &row, std::list<std::unique_ptr<ImageItem>>& frDetectionItemList)
{
    __android_log_print(ANDROID_LOG_DEBUG, TAG, "Detection exist for %s", row.imageFileName.c_str());
    for (int j = 0; j < row.noOfFaces; j++) {
        std::unique_ptr<ImageItem> imgItem = std::make_unique<ImageItem>();
        imgItem->SetOriginalImageFileName(row.imageFileName);
        std::vector<float> boundingBoxes;
        boundingBoxes.reserve(FD_NUM_OF_BOUNDINGBOX);
        for (int k = 0; k < FD_NUM_OF_BOUNDINGBOX; k++) {
            boundingBoxes.push_back(row.boundingBoxes.at(FD_NUM_OF_BOUNDINGBOX * j + k));
        }
        imgItem->setBoundingBox(boundingBoxes);
        imgItem->setConfidence(row.confidences.at(j));
        std::vector<float> landmarks;
        landmarks.reserve(FD_NUM_OF_LANDMARKS);
        for (int k = 0; k < FD_NUM_OF_LANDMARKS; k++) {
            landmarks.push_back(row.landmarks.at(FD_NUM_OF_LANDMARKS * j + k));
        }
        imgItem->setLandmark(landmarks);

        std::string faceFileName;
        float quality = 0.f;
        std::map<std::string, std::unique_ptr<ValueBase>> imgParams;
        imgParams["landmarks"] = std::make_unique<ToDGenericValue<std::vector<float>>>(landmarks);
        imgParams["row"] = std::make_unique<ToDGenericValue<MDRow&>>(row);
        imgParams["faceIndex"] = std::make_unique<ToDGenericValue<int>>(j);

        PostProcessingImage(imgParams,  row.imageFileName, faceFileName, quality);
        imgItem->SetFaceFileName(faceFileName);
        imgItem->setQuality(quality);

        frDetectionItemList.push_back(std::move(imgItem));
    }
}

void FaceDetection::FreeMemory(const Detections& det)
{
    if (det.bboxes != nullptr) {
        free(det.bboxes);
    }

    if (det.landmarks != nullptr) {
        free(det.landmarks);
    }

    if (det.scores != nullptr) {
        free(det.scores);
    }
}

Detections FaceDetection::DecodeRetinanet(const float *loc, const float *conf, const float *landms, const float *priors)
{
    auto& params = mConf->params;
    if (mConf->params.empty()) {
        __android_log_print(ANDROID_LOG_ERROR, TAG, "FaceDetection DecodeRetinanet - mConf->params is empty, return");
        Detections det;
        return det;
    }
    float confidenceThreshold = GENERIC_VAL(params["confidenceThreshold"], float);

    // count how many boxes pass the confidence threshold
    const int CONFIDENCE_ARRAY_COLUMNS_COUNT = 2;
    const int CONFIDENCE_COLUMN_IDX = 1;
    int totc = 0;
    for (int i = 0; i < NETWORK_OUTPUT_SIZE; i++) {
        if (conf[i * CONFIDENCE_ARRAY_COLUMNS_COUNT + CONFIDENCE_COLUMN_IDX] <= confidenceThreshold) {
            continue;
        }
        totc++;
    }
    Detections detections;
    if (totc > 0) {
        detections.bboxes = static_cast<float*>(malloc(totc * FD_NUM_OF_BOUNDINGBOX * sizeof(float)));
        detections.landmarks = static_cast<float*>(malloc(totc * FD_NUM_OF_LANDMARKS * sizeof(float)));
        detections.scores = static_cast<float*>(malloc(totc * sizeof(float)));
        // decode boxes, landmarks and scores
        RetinanetDecodeBoxes(detections, loc, conf, landms, priors);

        // NMS!
        std::vector<int> order(totc);
        std::iota(std::begin(order), std::end(order), 0);  // init vector with 0,1,..,totc-1

        QuicksortIndexByList(order.data(), detections.scores, 0, totc - 1);
        NMSPermuteInplace(detections, order);

        std::iota(std::begin(order), std::end(order), 0); // reset vector to 0,1,..,totc-1
        // Use NMS on  bounding boxes to find faces to keep
        NMSFilter(detections, order);
    }
    return detections;
}

void FaceDetection::RetinanetDecodeBoxes(const Detections &detections, const float *loc, const float *conf,
                                         const float *landms, const float *priors)
{
    auto& params = mConf->params;
    if (mConf->params.empty()) {
        __android_log_print(ANDROID_LOG_ERROR, TAG,
            "FaceDetection RetinanetDecodeBoxes - mConf->params is empty, return");
        return;
    }
    float confidenceThreshold = GENERIC_VAL(params["confidenceThreshold"], float);
    int curr_ix = 0;
    const float coff1 = 0.1;
    const float coff2 = 0.2;
    const int numOfPoints = 4;
    for (int i = 0; i < NETWORK_OUTPUT_SIZE; i++) {
        // filter out low confidence
        if (conf[i * 2 + 1] <= confidenceThreshold)  // 2 is used to get odd number
            continue;

        // boxes
        const float* lo4 = &loc[i * numOfPoints];
        const float* pi4 = &priors[i * numOfPoints];
        float* bo4 = &detections.bboxes[curr_ix * numOfPoints];
        // 0, 1, 2, 3 is the index of bbox or location
        bo4[0] = pi4[0] + lo4[0] * coff1 * pi4[0 + 2];
        bo4[1] = pi4[1] + lo4[1] * coff1 * pi4[1 + 2];
        bo4[2] = pi4[2] * exp(lo4[2] * coff2);
        bo4[3] = pi4[3] * exp(lo4[3] * coff2);
        bo4[0] -= bo4[2] / 2;
        bo4[1] -= bo4[3] / 2;
        bo4[2] += bo4[0];
        bo4[3] += bo4[1];
        bo4[0] *= FD_RESIZE_WIDTH;
        bo4[1] *= FD_RESIZE_HEIGHT;
        bo4[2] *= FD_RESIZE_WIDTH;
        bo4[3] *= FD_RESIZE_HEIGHT;

        // landmarks
        const float* lm10 = &landms[i * FD_NUM_OF_LANDMARKS];
        float* ls10 = &detections.landmarks[curr_ix * FD_NUM_OF_LANDMARKS];
        for (int j = 0; j < FD_NUM_OF_LANDMARKS; j++) {
            ls10[j] = pi4[j % 2] + lm10[j] * coff1 * pi4[j % 2 + 2];  // % 2 judging odd or even nums
            ls10[j] *= (j % 2 == 0) ? FD_RESIZE_WIDTH : FD_RESIZE_HEIGHT;  // % 2 judging odd or even nums
        }
        detections.scores[curr_ix] = -conf[2 * i + 1];  // 2 is used to get odd number
        curr_ix += 1;
    }
}

void FaceDetection::QuicksortIndexByList(int ixs[], const float list[], const int low, const int high)
{
    if (low < high) {
        int pivot = low;
        int i = low;
        int j = high;
        int temp;
        while (i < j) {
            while (list[ixs[i]] <= list[ixs[pivot]] && i < high)
                i++;
            while (list[ixs[j]] > list[ixs[pivot]])
                j--;
            if (i < j) {
                temp = ixs[i];
                ixs[i] = ixs[j];
                ixs[j] = temp;
            }
        }
        temp = ixs[j];
        ixs[j] = ixs[pivot];
        ixs[pivot] = temp;
        QuicksortIndexByList(ixs, list, low, j - 1);
        QuicksortIndexByList(ixs, list, j + 1, high);
    }
}

void FaceDetection::NMSPermuteInplace(const Detections &detections, std::vector<int> &order)
{
    // permute (inplace) boxes, landmarks and scores according to order:
    for (int i = 0; i < order.size(); i++) {
        int curr_pos = i;
        int from_pos = order[curr_pos];
        while ((from_pos >= 0) && (curr_pos != from_pos) && (order[from_pos] >= 0)) {
            // swap
            float tmpf = detections.scores[from_pos];
            detections.scores[from_pos] = detections.scores[curr_pos];
            detections.scores[curr_pos] = tmpf;
            for (int j = 0; j < FD_NUM_OF_LANDMARKS; j++) {
                tmpf = detections.landmarks[from_pos * FD_NUM_OF_LANDMARKS + j];
                detections.landmarks[from_pos * FD_NUM_OF_LANDMARKS + j] =
                    detections.landmarks[curr_pos * FD_NUM_OF_LANDMARKS + j];
                detections.landmarks[curr_pos * FD_NUM_OF_LANDMARKS + j] = tmpf;
            }
            for (int j = 0; j < FD_NUM_OF_BOUNDINGBOX; j++) {
                tmpf = detections.bboxes[from_pos * FD_NUM_OF_BOUNDINGBOX + j];
                detections.bboxes[from_pos * FD_NUM_OF_BOUNDINGBOX + j] =
                    detections.bboxes[curr_pos * FD_NUM_OF_BOUNDINGBOX + j];
                detections.bboxes[curr_pos * FD_NUM_OF_BOUNDINGBOX + j] = tmpf;
            }
            order[curr_pos] = -1;
            curr_pos = from_pos;
            from_pos = order[curr_pos];
        }
    }
}

static void CalcDetections(int count, float* det, std::vector<int> keep, int index)
{
    for (int j = 0; j < count; j++) {
        det[index * count + j] = det[keep[index] * count + j];
    }
}

void FaceDetection::NMSFilter(Detections &detections, std::vector<int> &order)
{
    if (mConf->params.empty()) {
        return;
    }
    float nmsThreshold = GENERIC_VAL(mConf->params["nmsThreshold"], float);

    int keep_count = 0;
    int order_count = order.size();
    std::vector<int> keep(order.size());

    while (order_count > 0) {
        int i = order[0];
        keep[keep_count] = i;
        keep_count++;
        float* bi4 = &detections.bboxes[i * FD_NUM_OF_BOUNDINGBOX];
        // 0, 1, 2, 3 is the index of bboxes bi
        float x1i = bi4[0];
        float y1i = bi4[1];
        float x2i = bi4[2];
        float y2i = bi4[3];
        float areai = (x2i - x1i + 1) * (y2i - y1i + 1);
        int order_ix = 0;
        for (int j = 1; j < order_count; j++) {
            int oj = order[j];
            float* bj4 = &detections.bboxes[oj * FD_NUM_OF_BOUNDINGBOX];
            float x1j = bj4[0];
            float xx1 = (x1j > x1i) ? x1j : x1i;
            float y1j = bj4[1];
            float yy1 = (y1j > y1i) ? y1j : y1i;
            float x2j = bj4[2];
            float xx2 = (x2j < x2i) ? x2j : x2i;
            float y2j = bj4[3];
            float yy2 = (y2j < y2i) ? y2j : y2i;

            float areaj = (x2j - x1j + 1) * (y2j - y1j + 1);
            float w = xx2 - xx1 + 1.0;
            float h = yy2 - yy1 + 1.0;
            w = (w < 0.0) ? 0.0 : w;
            h = (h < 0.0) ? 0.0 : h;
            float inter = w * h;
            float ovr = inter / (areai + areaj - inter);
            // filter by nms threshold
            if (ovr > nmsThreshold)
                continue;
            order[order_ix] = oj;
            order_ix += 1;
        }
        order_count = order_ix;
    }
    // push faces to keep to start of vectors.
    for (int i = 0; i < keep_count; i++) {
        detections.scores[i] = -detections.scores[keep[i]];
        CalcDetections(FD_NUM_OF_BOUNDINGBOX, detections.bboxes, keep, i);
        CalcDetections(FD_NUM_OF_LANDMARKS, detections.landmarks, keep, i);
    }
    detections.count = keep_count;
}

bool FaceDetection::PostProcessingImage(std::map<std::string, std::unique_ptr<ValueBase>>& imgParams,
                                        std::string imgFilename, std::string& faceFileName, float& quality)
{
    std::vector<float> landmarks = GENERIC_VAL(imgParams["landmarks"], std::vector<float>);
    MDRow& row = GENERIC_VAL(imgParams["row"], MDRow &);
    int faceIndex = GENERIC_VAL(imgParams["faceIndex"], int);
    const std::string chainDataPath = GetChainDataPath();

    // Face alignment
    float landmarks1[MAX_LANDMARKS][2];
    for (int j = 0; j < 2 * MAX_LANDMARKS; j++) {
        landmarks1[j / 2][j % 2] = landmarks.at(j);
    }

    auto& params = mConf->params;
    if (mConf->params.empty()) {
        __android_log_print(ANDROID_LOG_ERROR, TAG,
            "FaceDetection PostProcessingImage - mConf->params is empty, return");
        return false;
    }
    int smallImageWidth = GENERIC_VAL(params["cropWidth"], int);
    int smallImageHeight = GENERIC_VAL(params["cropHeight"], int);
    int numOfChannels = row.imageDimsBHWC[3];
    ImageSize srcImage (row.imageDimsBHWC[2], row.imageDimsBHWC[1], numOfChannels);
    std::unique_ptr<CVEngine> cvEngine = std::make_unique<CVEngine>();
    float* smallImage = cvEngine->FaceCrop(row.image.Data(), srcImage,
                                           landmarks1, smallImageWidth, smallImageHeight);

    // save small image
    faceFileName = std::move(imgFilename);
    const std::regex slash("/");
    std::vector<std::string> values {
        std::sregex_token_iterator(faceFileName.begin(), faceFileName.end(), slash, -1),
        std::sregex_token_iterator()
    };

    faceFileName = values.at(values.size() - 1);
    std::string key = ".";
    std::size_t found = faceFileName.rfind(key);
    if (found != std::string::npos) {
        faceFileName.replace(found, key.length(), "_");
    }
    faceFileName += "_" + std::to_string(faceIndex) + ".bin";
    faceFileName = chainDataPath + "/output/" + faceFileName;

    int writeSuccess = MindDataAdapter::WriteImage<float>(faceFileName, smallImage,
        smallImageHeight, smallImageWidth, numOfChannels);

    __android_log_print(ANDROID_LOG_DEBUG, TAG, "Write image %s", faceFileName.c_str());
    if (writeSuccess != 0) {
        return false;
    }
    __android_log_print(ANDROID_LOG_DEBUG, TAG, "Write image SUCCEEDED");

    if (g_preemptiveModeFlag) {
        delete[] smallImage;
        return false;
    }

    // Face quality, 3 means RGB channels
    quality = cvEngine->ImageQuality(smallImage, smallImageWidth, smallImageHeight, numOfChannels == 3);

    delete[] smallImage;

    return true;
}

float* FaceDetection::CreatePriors(int imgH, int imgW)
{
    const int SCALE = 2;
    int steps = 4;
    int count = 0;
    for (int ix = 0; ix < 3; ix++) {
        steps *= 2;
        count += ceil((static_cast<float>(imgH)) / steps) *
            ceil((static_cast<float>(imgW)) / steps) * SCALE * FD_NUM_OF_BOUNDINGBOX;
    }
    float* anchors = nullptr;
    anchors = static_cast<float*>(malloc(sizeof(float) * count));
    steps = 4;
    int mz = 4;
    int ix = 0;
    for (int ind = 0; ind < 3; ind++) {
        mz *= 4;
        steps *= 2;
        for (int i = 0; i < ceil((static_cast<float>(imgH)) / steps); i++) {
            for (int j = 0; j < ceil((static_cast<float>(imgW)) / steps); j++) {
                float min_size = mz;
                for (int k = 0; k < 2; k++) {
                    const float ROUNDING = 0.5;
                    anchors[ix++] = (j + ROUNDING) * (static_cast<float>(steps)) / imgW;
                    anchors[ix++] = (i + ROUNDING) * (static_cast<float>(steps)) / imgH;
                    anchors[ix++] = min_size / imgW;
                    anchors[ix++] = min_size / imgH;
                    min_size *= 2;
                }
            }
        }
    }
    return anchors;
}


bool FaceDetection::CheckMDErrors(MDRow *row, int success, std::string imgFileName)
{
    if (success == 1) {
        __android_log_print(ANDROID_LOG_INFO, TAG,
                            "Attention: FD File: %s has bigger size than legitimate >=%dM pixels",
                            imgFileName.c_str(), Conf::GetInstance().GetMaximumImageSize());
        row->labels.clear();
        row->labels.push_back(BIG_IMAGE);
        return true;
    }

    if (row->image.Empty()) {
        __android_log_print(ANDROID_LOG_INFO, TAG, "Attention: FD File: %s has WRONG_IMAGE input. Size =%d",
                            imgFileName.c_str(), row->image.Size());
        row->labels.clear();
        row->labels.push_back(WRONG_IMAGE);
        return true;
    }

    return false;
}
