/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2020-2020. All rights reserved.
 */

#include "Embeddings.h"

#include <CV/CVEngine.h>

#include "DistanceHelper.h"

Embeddings::Embeddings(ToDConf *inConf) : ToDAlgorithm(inConf)
{
    auto& params = mConf->params;
    if (params.empty()) {
        __android_log_print(ANDROID_LOG_ERROR, TAG, "Embeddings - params is empty, return");
        return;
    }
    if (params.find("modelPath") == params.end()) {
        __android_log_print(ANDROID_LOG_ERROR, TAG, "Error in Embedding - Model path was not found,  Exiting.");
        return;
    }
    if (params.find("modelOutputTensorNames") == params.end()) {
        __android_log_print(ANDROID_LOG_ERROR, TAG, "Error in Embedding - Model Output Tensor Names were not found,"
                            "Exiting.");
        return;
    }

    params["resizeWidth"] = std::make_unique<ToDGenericValue<int>>(RESIZE_WIDTH);
    params["resizeHeight"] = std::make_unique<ToDGenericValue<int>>(RESIZE_HEIGHT);
    params["cropWidth"] = std::make_unique<ToDGenericValue<int>>(CROP_WIDTH);
    params["cropHeight"] = std::make_unique<ToDGenericValue<int>>(CROP_HEIGHT);
    params["normalizeDenominator"] = std::make_unique<ToDGenericValue<int>>(DENOMINATOR);
    params["normalizeMean"] = std::make_unique<ToDGenericValue<std::vector<float>>>(MEAN);
    params["normalizeStd"] = std::make_unique<ToDGenericValue<std::vector<float>>>(STD);
    params["modelOutputSize"] = std::make_unique<ToDGenericValue<int>>(EMBEDDING_OUTPUT_LENGTH);
}

void Embeddings::InitMDBuffers(MDAlbum& albumConf, std::vector<int>& resizeVec,
    std::vector<int>& cropVec, std::string folder, std::string filename)
{
    std::string chainDataPath = GetChainDataPath();
    auto& params = mConf->params;
    if (params.empty()) {
        __android_log_print(ANDROID_LOG_ERROR, TAG, "Embeddings InitMDBuffers - params is empty, return");
        return;
    }
    albumConf.SetPaths(chainDataPath + "/json", chainDataPath + "/schema.json", chainDataPath + "/output");

    resizeVec.push_back(GENERIC_VAL(params["resizeWidth"], int));
    resizeVec.push_back(GENERIC_VAL(params["resizeHeight"], int));

    cropVec.push_back(GENERIC_VAL(params["cropWidth"], int));
    cropVec.push_back(GENERIC_VAL(params["cropHeight"], int));
    albumConf.SetSizes(resizeVec, cropVec);
    albumConf.SetStats(GENERIC_VAL(params["normalizeDenominator"], int),
                       GENERIC_VAL(params["normalizeMean"], std::vector<float>),
                       GENERIC_VAL(params["normalizeStd"], std::vector<float>));
    albumConf.SetEmbeddingsSize(GENERIC_VAL(params["modelOutputSize"], int));
    albumConf.SetcolumnsToRead({"image", "image_filename", "_embedding"});
    albumConf.SetMaxImageSize(Conf::GetInstance().GetMaximumImageSize() * ONE_MILION);

    if (!filename.empty()) {
        int index = FileHelper::GetInstance().GetJsonIndex(chainDataPath, folder + "/" + filename);
        albumConf.SetIdToRead(index);
    }
}

bool Embeddings::CheckMDErrors(int success, MDRow* row)
{
    bool status = false;
    if (success == 1) {
        __android_log_print(ANDROID_LOG_INFO, TAG,
                            "Attention: ENB0 File: %s has bigger size than "
                            "legitimate >=%dM pixels",
                            row->imageFileName.c_str(), Conf::GetInstance().GetMaximumImageSize());
        row->labels.clear();
        row->labels.push_back(BIG_IMAGE);
        row->updatedColumns = {"label"};
        status = true;
    }

    if (row->image.Size() == 0) {
        __android_log_print(ANDROID_LOG_INFO, TAG, "Attention: ENB0 File: %s has WRONG_IMAGE input. Size =%d",
                            row->imageFileName.c_str(), row->image.Size());
        row->labels.clear();
        row->labels.push_back(WRONG_IMAGE);
        row->updatedColumns = {"label"};
        status = true;
    }
    return status;
}

std::vector<float> Embeddings::GetNormalizedImage(const MDRow *row,
    const std::map<std::string, std::unique_ptr<ValueBase>>& params)
{
    ImageSize srcImage(row->imageDimsBHWC[2], row->imageDimsBHWC[1], row->imageDimsBHWC[3]);
    return CVEngine::NormalizeImage<uint8_t>(
        row->image.Data(), GENERIC_VAL(params.at("normalizeDenominator"), int),
        GENERIC_VAL(params.at("normalizeMean"), std::vector<float>),
        GENERIC_VAL(params.at("normalizeStd"), std::vector<float>), srcImage
    );
}

ToDResults* Embeddings::EvalLoop(std::string folder, std::string filename)
{
    std::map<std::string, std::vector<float>> modelOutput;
    int maxImages = FileHelper::GetInstance().CreateDataFiles(GetChainDataPath(), folder, filename);
    MDAlbum albumConf;
    std::vector<int> resizeVec, cropVec;
    InitMDBuffers(albumConf, resizeVec, cropVec, folder, filename);

    std::unique_ptr<MindDataAdapter> mdAdapter = std::make_unique<MindDataAdapter>(albumConf);

    auto& params = mConf->params;
    if (params.empty()) {
        return new ToDResults;
    }
    int outputSize = GENERIC_VAL(params["modelOutputSize"], int);

    MDRow row;
    int index = 0;

    mindspore::session::LiteSession* session =
        MSLiteAdapter::GetInstance().CreateMsSession(GENERIC_VAL(params["modelPath"], std::string), false);

    struct timespec c_start1 {};
    TICK(c_start1);
    int success = mdAdapter->GetNext(row);
    Statistics::GetInstance().UpdateLatency(">>> Latency Embedding[0] MD preprocessing: ", TOCK(c_start1), 1);

    while (success >= 0 && !g_preemptiveModeFlag) {
        std::string imgFileName = row.imageFileName;

        if (CheckMDErrors(success, &row)) {
            mdAdapter->UpdateRow(&row);
            success = mdAdapter->GetNext(row);
            continue;
        }

        if (row.embeddings.empty()) {
            // idx 1 is H, idx 2 is W, idx 3 is C
            TICK(c_start1);
            std::vector<float> NormalizedImage = GetNormalizedImage(&row, params);
            Statistics::GetInstance().UpdateLatency(">>> Latency Embedding[0] normalize: ", TOCK(c_start1), 1);

            struct timespec c_start2 {};
            TICK(c_start2);
            MSLiteAdapter::GetInstance().RunMSLiteModel(session, NormalizedImage.data());
            std::vector<float *> output = MSLiteAdapter::GetInstance().GetMSLiteModelOutput(
                session, GENERIC_VAL(params["modelOutputTensorNames"], std::string));
            float* pEmbeddings = output.at(0);
            Statistics::GetInstance().UpdateLatency(">>> Latency Embedding[1] model: ", TOCK(c_start2), 1);
            DistanceHelper::Normalize(pEmbeddings, EMBEDDING_OUTPUT_LENGTH);

            row.embeddings.assign(pEmbeddings, pEmbeddings + outputSize);
            row.updatedColumns = {"_embedding"};
            mdAdapter->UpdateRow(&row);
        }
        std::vector<float> embeddings(row.embeddings.data(), row.embeddings.data() + outputSize);
        modelOutput.insert(std::make_pair(imgFileName, embeddings));

        __android_log_print(ANDROID_LOG_DEBUG, TAG, "File: %s  (%d/%d)", imgFileName.c_str(), ++index, maxImages);

        success = mdAdapter->GetNext(row);
    }

    MSLiteAdapter::GetInstance().Reset();

    auto results = new ToDResults;
    results->modelOutputKey = "EmbeddingsResults";
    results->params["EmbeddingsResults"] = std::make_unique<ToDGenericValue<std::map<std::string,
        std::vector<float>>>>(modelOutput);
    return results;
}
