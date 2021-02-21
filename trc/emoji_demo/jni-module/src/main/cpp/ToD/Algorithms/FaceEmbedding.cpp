/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2020-2020. All rights reserved.
 */

#include <Core/ToDAPI.h>
#include "FaceEmbedding.h"

#include "CV/CVEngine.h"

FaceEmbedding::FaceEmbedding(ToDConf *inConf) : ToDAlgorithm(inConf)
{
    auto& params = mConf->params;
    if (mConf->params.empty()) {
        __android_log_print(ANDROID_LOG_ERROR, TAG, "FaceEmbedding - mConf->params is empty, return");
        return;
    }
    if (params.find("modelPath") == params.end()) {
        __android_log_print(ANDROID_LOG_ERROR, TAG, "Error in FaceEmbedding - Model path was not found,  Exiting.");
        return;
    }

    if (params.find("modelOutputTensorNames") == params.end()) {
        __android_log_print(ANDROID_LOG_ERROR, TAG,
            "Error in FaceEmbedding - Model Output Tensor Names were not found,  Exiting.");
        return;
    }

    params["normalizeDenominator"] = std::make_unique<ToDGenericValue<int>>(FE_DENOMINATOR);
    params["normalizeMean"] = std::make_unique<ToDGenericValue<std::vector<float>>>(FE_MEAN);
    params["normalizeStd"] = std::make_unique<ToDGenericValue<std::vector<float>>>(FE_STD);
    params["modelOutputSize"] = std::make_unique<ToDGenericValue<int>>(FE_OUTPUT_LENGTH);
}

bool FaceEmbedding::CheckMDErrors(int success, const MDRow& row)
{
    bool status = false;
    if (success == 1 || std::find(row.labels.begin(), row.labels.end(), BIG_IMAGE) != row.labels.end()) {
        __android_log_print(ANDROID_LOG_INFO, TAG,
                            "Attention: FE File: %s has bigger size than legitimate >=%dM pixels",
                            row.imageFileName.c_str(), Conf::GetInstance().GetMaximumImageSize());
        status = true;
    }

    if (std::find(row.labels.begin(), row.labels.end(), WRONG_IMAGE) != row.labels.end()) {
        __android_log_print(ANDROID_LOG_INFO, TAG, "Attention: FE File: %s has WRONG_IMAGE input. Size =%d",
                            row.imageFileName.c_str(), row.image.Size());
        status = true;
    }

    if (row.noOfFaces == 0) {
        status = true;
    }

    return status;
}

void FaceEmbedding::HandleFaceEmbedding(int faceId, MDRow* row,
    std::list<std::unique_ptr<ImageItem>>& frEmbeddingList, float* pEmbeddings,
    std::vector<float>& faceEmbeddings)
{
    if (pEmbeddings != nullptr) {
        DistanceHelper::Normalize(pEmbeddings, FE_OUTPUT_LENGTH);

        std::vector<float> faceEmbedding;
        faceEmbedding.reserve(FE_OUTPUT_LENGTH);
        for (int j = 0; j < FE_OUTPUT_LENGTH; j++) {
            faceEmbedding.push_back(pEmbeddings[j]);
        }
        faceEmbeddings.insert(faceEmbeddings.end(), faceEmbedding.begin(), faceEmbedding.end());

        std::unique_ptr<ImageItem> imgItem = std::make_unique<ImageItem>();
        imgItem->SetOriginalImageFileName(row->imageFileName);
        imgItem->SetFaceEmbedding(faceEmbedding);
        imgItem->SetFaceFileName(row->faceFileNames[faceId]);
        frEmbeddingList.push_back(std::move(imgItem));

        row->faceEmbeddings = faceEmbeddings;
        row->updatedColumns = {"_faceEmbeddings"};
    } else {
        __android_log_print(ANDROID_LOG_DEBUG, TAG,
                            "FE - Skipping %s face=%d since embeddings have "
                            "been calculated before",
                            row->imageFileName.c_str(), faceId);
        std::unique_ptr<ImageItem> imgItem = std::make_unique<ImageItem>();
        imgItem->SetOriginalImageFileName(row->imageFileName);
        std::vector<float> faceEmbedding;
        faceEmbedding.reserve(FE_OUTPUT_LENGTH);
        for (int j = 0; j < FE_OUTPUT_LENGTH; ++j) {
            faceEmbedding.push_back(row->faceEmbeddings[faceId * FE_OUTPUT_LENGTH + j]);
        }
        imgItem->SetFaceEmbedding(faceEmbedding);
        imgItem->SetFaceFileName(row->faceFileNames[faceId]);
        frEmbeddingList.push_back(std::move(imgItem));
    }
}

std::unique_ptr<MindDataAdapter> FaceEmbedding::InitMDAdapter(const std::string &folder, const std::string &filename)
{
    std::string chainDataPath = GetChainDataPath();
    MDAlbum albumConf;
    albumConf.SetPaths(chainDataPath + "/json", chainDataPath + "/schema.json", chainDataPath + "/output");

    auto& params = mConf->params;
    if (mConf->params.empty()) {
        __android_log_print(ANDROID_LOG_ERROR, TAG, "FaceEmbedding InitMDAdapter- mConf->params is empty, return");
        std::unique_ptr<MindDataAdapter> p;
        return p;
    }
    albumConf.SetEmbeddingsSize(MAX_FACES * GENERIC_VAL(params["modelOutputSize"], int));

    albumConf.SetcolumnsToRead({"image_filename", "_faceFileNames", "_noOfFaces", "label", "_faceEmbeddings"});

    if (!filename.empty()) {
        int index = FileHelper::GetInstance().GetJsonIndex(chainDataPath, folder + "/" + filename);
        albumConf.SetIdToRead(index);
    }
    albumConf.SetMaxImageSize(Conf::GetInstance().GetMaximumImageSize() * ONE_MILION);
    return std::make_unique<MindDataAdapter>(albumConf);
}

void FaceEmbedding::DeleteImagesAndResetAdapter(std::vector<std::string> imagesToDelete)
{
    for (const auto& path : imagesToDelete) {
        FileHelper::GetInstance().DeleteFile(path);
    }

    MSLiteAdapter::GetInstance().Reset();  // in order to save memory
}

ToDResults* FaceEmbedding::EvalLoop(std::string folder, std::string filename)
{
    std::map<std::string, std::list<std::unique_ptr<ImageItem>>> modelOutput;

    std::unique_ptr<MindDataAdapter> mdAdapter = InitMDAdapter(folder, filename);
    if (mConf->params.empty()) {
        return new ToDResults;
    }
    mindspore::session::LiteSession* session =
        MSLiteAdapter::GetInstance().CreateMsSession(GENERIC_VAL(mConf->params["modelPath"], std::string), false);

    std::vector<std::string> imagesToDelete;
    MDRow row;
    struct timespec c_start1 {};
    int success = mdAdapter->GetNext(row);

    while (success >= 0 && !g_preemptiveModeFlag) {
        if (CheckMDErrors(success, (MDRow &) row)) {
            success = mdAdapter->GetNext(row);
            continue;
        }

        std::list<std::unique_ptr<ImageItem>> frEmbeddingList;
        std::vector<float> faceEmbeddings;
        int h, w, c;
        for (int i = 0; i < row.noOfFaces; i++) {
            if (row.faceFileNames[i].empty()) {
                continue;
            }

            if (row.faceEmbeddings.size() == row.noOfFaces * FE_OUTPUT_LENGTH) {
                HandleFaceEmbedding(i, &row, frEmbeddingList, nullptr, faceEmbeddings);
            } else {
                TICK(c_start1);
                auto imageRead = MindDataAdapter::ReadImage<float>(row.faceFileNames[i], h, w, c);

                std::vector<float> v = CVEngine::NormalizeImage<float>(
                    imageRead.data(), GENERIC_VAL(mConf->params["normalizeDenominator"], int),
                    GENERIC_VAL(mConf->params["normalizeMean"], std::vector<float>),
                    GENERIC_VAL(mConf->params["normalizeStd"], std::vector<float>), ImageSize(w, h, c));

                float* inputData = v.data();
                Statistics::GetInstance().UpdateLatency(">>> Latency FE[0] pre-processing: ", TOCK(c_start1), 1);

                TICK(c_start1);
                MSLiteAdapter::GetInstance().RunMSLiteModel(session, inputData);
                std::vector<float *> output = MSLiteAdapter::GetInstance().GetMSLiteModelOutput(
                    session, GENERIC_VAL(mConf->params["modelOutputTensorNames"], std::string));
                float* pEmbeddings = output.at(0);
                Statistics::GetInstance().UpdateLatency(">>> Latency FE[1] model: ", TOCK(c_start1), 1);

                HandleFaceEmbedding(i, &row, frEmbeddingList, pEmbeddings, faceEmbeddings);
                imagesToDelete.push_back(row.faceFileNames[i]);
                mdAdapter->UpdateRow(&row);
            }
        }

        modelOutput.insert(std::make_pair(row.imageFileName, std::move(frEmbeddingList)));

        success = mdAdapter->GetNext(row);
    }

    DeleteImagesAndResetAdapter(imagesToDelete);
    return ToDAPI::GetResult(std::move(modelOutput), "FaceEmbeddingsResults");
}
