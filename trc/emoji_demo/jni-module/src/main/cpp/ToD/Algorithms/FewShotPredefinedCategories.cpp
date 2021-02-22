/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2020-2020. All rights reserved.
 */

#include "FewShotPredefinedCategories.h"

FewShotPredefinedCategories::FewShotPredefinedCategories(ToDConf *inConf)
    : FewShotLearning(inConf)
{
    auto& params = mConf->params;
    if (mConf->params.empty()) {
        __android_log_print(ANDROID_LOG_ERROR, TAG, "FaceDetection - mConf->params is empty, return");
        return;
    }
    // read and parse categories file
    if (params.find("categoriesMappingPath") != params.end()) {
        std::string categoriesFilePath = GENERIC_VAL(params["categoriesMappingPath"], std::string);
        std::unique_ptr<CategoryHelper> categoryHelper = std::make_unique<CategoryHelper>();
        categoryHelper->LoadFile(categoriesFilePath);
        centroids = categoryHelper->GetCentroids();
        quantities = categoryHelper->GetQuantities();
        thresholds = categoryHelper->GetThresholds();
        labels = categoryHelper->GetLabels();
    }
}

ToDResults* FewShotPredefinedCategories::Calc(std::string folder, std::string filename)
{
    std::string chainDataPath = GetChainDataPath();
    int index = -1;
    if (!filename.empty()) {
        index = FileHelper::GetInstance().GetJsonIndex(chainDataPath, folder + "/" + filename);
    }

    struct timespec c_start1 {};
    bool isFaceChain = chainDataPath.find("Faces") != std::string::npos;
    if (isFaceChain) {
        TICK(c_start1);
        PopulatePointsForDBScan(index);
        Statistics::GetInstance().UpdateLatency(">>> Latency FSPC Face[0] populate: ", TOCK(c_start1), 1);
    }

    std::map<std::string, std::vector<std::tuple<std::string, std::string, float>>> filesToLabelsMap;
    TICK(c_start1);
    bool needToParse = RunMainLoop(folder, filename, &filesToLabelsMap, index);
    Statistics::GetInstance().UpdateLatency(">>> Latency FSPC[1] RunMainLoop: ", TOCK(c_start1), 1);

    if (isFaceChain && needToParse) {
        TICK(c_start1);
        ParseDBScanResults(&filesToLabelsMap, chainDataPath, folder, filename);
        Statistics::GetInstance().UpdateLatency(">>> Latency FSPC Face[2] parse DBSCAN: ", TOCK(c_start1), 1);
    }

    RemoveDuplicateLabels(&filesToLabelsMap);

    auto results = new ToDResults;
    results->modelOutputKey = "FewShotPredefinedCategoriesResults";
    results->params["FewShotPredefinedCategoriesResults"] = std::make_unique<
            ToDGenericValue<std::map<std::string, std::vector<std::tuple<std::string, std::string, float>>>>>(
            filesToLabelsMap);
    return results;
}


bool FewShotPredefinedCategories::RunMainLoop(const std::string &folder, const std::string &filename,
    std::map<std::string, std::vector<std::tuple<std::string, std::string, float>>> *filesToLabelsMap,
    int index) const
{
    struct timespec c_start1 {};

    std::string chainDataPath = GetChainDataPath();
    bool isFaceChain = chainDataPath.find("Faces") != std::string::npos;

    std::unique_ptr<MindDataAdapter> mdAdapter = InitMDAdapter(index, chainDataPath);
    MDRow row;
    bool needToParse = false;
    TICK(c_start1);
    int success = mdAdapter->GetNext(row);
    while (success >= 0 && !g_preemptiveModeFlag) {
        std::string imgFileName = row.imageFileName;

        bool hasMDError = CheckMDErrors(filesToLabelsMap, row, success, imgFileName);
        if (hasMDError) {
            success = mdAdapter->GetNext(row);
            continue;
        }
        Statistics::GetInstance().UpdateLatency(">>> Latency FSPC [1.1] MD Fetching: ", TOCK(c_start1), 1);

        if (std::find(row.labels.begin(), row.labels.end(), "unlabeld") != row.labels.end()) {
            row.labels.clear();
        }

        struct HandleNewImageParams params;
        params.folder = folder;
        params.filename = filename;
        params.isFaceChain = isFaceChain;
        params.imgFileName = imgFileName;
        if (row.labels.empty()) {
            TICK(c_start1);
            HandleNewImages(&params, mdAdapter, filesToLabelsMap, &row, &needToParse);
            Statistics::GetInstance().UpdateLatency(">>> Latency FSPC [1.2] Handle New Images: ", TOCK(c_start1), 1);
        } else { // Labels are exists
            TICK(c_start1);
            needToParse = HandleExistingImages(filesToLabelsMap, isFaceChain, row, imgFileName);
            Statistics::GetInstance().UpdateLatency(">>> Latency FSPC [1.3] Handle Existing Images: ", TOCK(c_start1), 1);
        }

        if (g_preemptiveModeFlag) {
            break;
        }

        success = mdAdapter->GetNext(row);
    }

    return needToParse;
}

std::unique_ptr<MindDataAdapter> FewShotPredefinedCategories::InitMDAdapter(int index,
    const std::string &chainDataPath) const
{
    MDAlbum albumConf;
    albumConf.SetPaths(chainDataPath + "/json", chainDataPath + "/schema.json", chainDataPath + "/output");
    albumConf.SetcolumnsToRead({"image_filename", "_embedding", "_faceFileNames", "_faceEmbeddings", "_noOfFaces",
        "label", "_imageQualities"});

    albumConf.SetMaxImageSize(Conf::GetInstance().GetMaximumImageSize() * ONE_MILION);

    if (index > -1) {
        albumConf.SetIdToRead(index);
    }

    std::unique_ptr<MindDataAdapter> mdAdapter = std::make_unique<MindDataAdapter>(albumConf);
    return mdAdapter;
}

bool FewShotPredefinedCategories::HandleExistingImages(
    std::map<std::string, std::vector<std::tuple<std::string, std::string, float>>> *filesToLabelsMap,
    bool isFaceChain, const MDRow &row, const std::string &imgFileName) const
{
    bool needToParse = false;
    if (!isFaceChain) { // means it's events chain
        __android_log_print(ANDROID_LOG_DEBUG, TAG,
                            "Loading events labels from json since already calculated %s labels=%s",
                            imgFileName.c_str(),
                            row.labels[0].c_str());
        std::vector<std::tuple<std::string, std::string, float>> vec;
        for (auto &label : row.labels) {
            vec.emplace_back("", label, -1);
        }
        filesToLabelsMap->insert(std::make_pair(imgFileName, vec));
    } else if (!row.faceEmbeddings.empty()) {
        needToParse = true;
    }
    return needToParse;
}

void FewShotPredefinedCategories::HandleNewImages(const struct HandleNewImageParams *params,
    const std::unique_ptr<MindDataAdapter> &mdAdapter,
    std::map<std::string, std::vector<std::tuple<std::string, std::string, float>>> *filesToLabelsMap,
    MDRow *row, bool *needToParse) const
{
    struct timespec c_start1 {};
    if (params->isFaceChain) {
        __android_log_print(ANDROID_LOG_DEBUG, TAG, "%d faces found in file %s",
                            row->noOfFaces,
                            params->imgFileName.c_str());

        if (row->noOfFaces == 0) {
            std::string label = "NO FACES";
            float cos = -1;
            if (params->filename.empty() || (params->imgFileName == params->folder + "/" + params->filename)) {
                UpdateFileToLabelsMap(params->imgFileName, filesToLabelsMap, "", label, cos);
            }
            row->labels.push_back(label);
        } else {
            *needToParse = true;
        }
    } else if (!row->embeddings.empty()) {
        TICK(c_start1);
        HandleEvents(row, filesToLabelsMap, params->imgFileName);
        Statistics::GetInstance().UpdateLatency(">>> Latency FSPC [1.2.1] Handle Events: ", TOCK(c_start1), 1);
    }

    // sorting results by cosine distance
    std::vector<std::tuple<std::string, std::string, float>>& vec = (*filesToLabelsMap)[params->imgFileName];
    std::sort(vec.begin(), vec.end(),
              [](auto& left, auto& right) { return std::get<2>(left) > std::get<2>(right); });  // 2 is the index

    if (!params->isFaceChain) {
        row->labels.clear();
        for (auto item: vec) {
            row->labels.push_back(std::get<1>(item));
        }
    }

    row->updatedColumns = {"label"};
    (*mdAdapter).UpdateRow(row);
}


void FewShotPredefinedCategories::HandleEvents(MDRow *row,
    std::map<std::string, std::vector<std::tuple<std::string, std::string, float>>> *filesToLabelsMap,
    const std::string &imgFileName) const
{
    bool match = false;
    std::vector<float> candidate = row->embeddings;

    for (int i = 0; i < labels.size(); i++) {
        std::vector<float> tempCentroids = centroids[i];
        for (float& centroid : tempCentroids) { // normalized by dividing sum/quantity
            centroid /= quantities[i];
        }
        float cos = DistanceHelper::CosineSimilarity(tempCentroids, candidate);
        __android_log_print(ANDROID_LOG_DEBUG, TAG, "GSPC fileName = %s for label=%s cosine=%f", imgFileName.c_str(),
                            labels[i].c_str(), cos);
        int findMatch = 0;
        if (cos >= thresholds[i]) {
            UpdateFileToLabelsMap(imgFileName, filesToLabelsMap, "", labels[i], cos);
            row->labels.push_back(labels[i]);
            findMatch = 1;
        }
        match |= findMatch;
    }

    if (!match) {
        std::vector<std::tuple<std::string, std::string, float>> vec;
        std::string label = "Other";
        row->labels.push_back(label);
        vec.emplace_back("", label, -1);
        filesToLabelsMap->insert(std::make_pair(imgFileName, vec));
    }
}

bool FewShotPredefinedCategories::CheckMDErrors(
    std::map<std::string, std::vector<std::tuple<std::string, std::string, float>>> *filesToLabelsMap,
    const MDRow &row, int success, const std::string &imgFileName) const
{
    bool hasMDError = false;
    const int imageTooBigError = -2;
    const int wrongImageTypeError = -3;

    if (success == 1 || std::find(row.labels.begin(), row.labels.end(), BIG_IMAGE) != row.labels.end()) {
        __android_log_print(ANDROID_LOG_INFO, TAG,
                            "Attention: FSPC File: %s has bigger size than "
                            "legitimate >=%dM pixels",
                            imgFileName.c_str(), Conf::GetInstance().GetMaximumImageSize());
        std::vector<std::tuple<std::string, std::string, float>> vec;
        vec.emplace_back("", "", imageTooBigError);
        (*filesToLabelsMap).insert(std::make_pair(imgFileName, vec));
        hasMDError = true;
    }

    if (std::find(row.labels.begin(), row.labels.end(), WRONG_IMAGE) != row.labels.end()) {
        __android_log_print(ANDROID_LOG_INFO, TAG, "Attention: FSPC File: %s has WRONG_IMAGE input. Size =%d",
                            imgFileName.c_str(), row.image.Size());
        std::vector<std::tuple<std::string, std::string, float>> vec;
        vec.emplace_back("", "", wrongImageTypeError);
        (*filesToLabelsMap).insert(std::make_pair(imgFileName, vec));
        hasMDError = true;
    }

    return hasMDError;
}

void FewShotPredefinedCategories::UpdateFileToLabelsMap(
    const std::string& imgFileName,
    std::map<std::string, std::vector<std::tuple<std::string, std::string, float>>> *filesToLabelsMap,
    const std::string& previousLabel, const std::string& label, float cos)
{
    if (filesToLabelsMap->find(imgFileName) != filesToLabelsMap->end()) {
        std::vector<std::tuple<std::string, std::string, float>>& vec = (*filesToLabelsMap)[imgFileName];
        vec.emplace_back(previousLabel, label, cos);
    } else {
        std::vector<std::tuple<std::string, std::string, float>> vec;
        vec.emplace_back(previousLabel, label, cos);
        filesToLabelsMap->insert(std::make_pair(imgFileName, vec));
    }
}

void FewShotPredefinedCategories::ParseDBScanResults(
    std::map<std::string, std::vector<std::tuple<std::string, std::string, float>>> *filesToLabelsMap,
    std::string chainDataPath, std::string folder, std::string filename) const
{
    int maximalId = 1;
    int maxClusters = DBScan::GetInstance().Run();
    if (maxClusters > 1) {
        maximalId = maxClusters;
    }

    if (g_preemptiveModeFlag) {
        return;
    }

    std::vector<std::unique_ptr<Point>> uncategorized = HandleCategorizedFaces(
        folder + "/" + filename, filesToLabelsMap, chainDataPath, &maximalId);

    HandleUnCategorizedFaces(folder + "/" + filename, maximalId, uncategorized, filesToLabelsMap,
        chainDataPath);

    if (g_preemptiveModeFlag) {
        return;
    }

    for (const auto& item : *filesToLabelsMap) {
        SaveLabelToJson(chainDataPath, item.first, item.second);
    }
}

void FewShotPredefinedCategories::HandleUnCategorizedFaces(const std::string &origFileName,
    int maximalId, const std::vector<std::unique_ptr<Point>> &uncategorized,
    std::map<std::string, std::vector<std::tuple<std::string, std::string, float>>> *filesToLabelsMap,
    const std::string &chainDataPath) const
{
    std::vector<std::pair<std::vector<float>, std::string>> embeddingToLabel;
    auto it = uncategorized.begin();
    while (it != uncategorized.end()) {
        std::string imgFileName = (*it)->imgFileName;

        auto embedding = (*it)->embedding;
        std::string label = std::to_string(++maximalId);

        // find similarity between noise ids
        if (embeddingToLabel.empty()) {
            embeddingToLabel.emplace_back(embedding, label);
        } else {
            float maxDistance = -2;
            for (auto& i : embeddingToLabel) {
                float distance = DistanceHelper::CosineSimilarity(i.first, embedding);
                float threshold = Conf::GetInstance().GetFaceMatchingDefaultThreshold();
                if (distance >= threshold && distance >= maxDistance) {
                    if (label == std::to_string(maximalId + 1)) {
                        label = std::to_string(--maximalId);
                    }
                    label = i.second;
                    maxDistance = distance;
                }
            }
            embeddingToLabel.emplace_back(embedding, label);
        }

        // add noiseID new label
        float cos = -4;
        std::map<std::string, std::unique_ptr<ValueBase>> returnLabelsParams;
        returnLabelsParams["chainDataPath"] = std::make_unique<ToDGenericValue<std::string>>(chainDataPath);
        returnLabelsParams["origFileName"] = std::make_unique<ToDGenericValue<std::string>>(origFileName);
        returnLabelsParams["imgFileName"] = std::make_unique<ToDGenericValue<std::string>>(imgFileName);
        returnLabelsParams["label"] = std::make_unique<ToDGenericValue<std::string>>(label);
        returnLabelsParams["cos"] = std::make_unique<ToDGenericValue<float>>(cos);
        UpdateReturnLabels(returnLabelsParams, filesToLabelsMap,
                           const_cast<std::unique_ptr<Point> &>(*it));
        it++;

        if (g_preemptiveModeFlag) {
            return;
        }
    }
}

std::vector<std::unique_ptr<Point>> FewShotPredefinedCategories::HandleCategorizedFaces(const std::string &origFileName,
    std::map<std::string, std::vector<std::tuple<std::string, std::string, float>>> *filesToLabelsMap,
    const std::string &chainDataPath,
    int *maximalId) const
{
    std::vector<std::unique_ptr<Point>> points = DBScan::GetInstance().GetPoints();

    std::vector<std::unique_ptr<Point>> uncategorized;

    for (auto& point : points) {
        std::string imgFileName = point->imgFileName;

        if (!point->isUpdated) {
            continue;
        }

        if (point->clusterID == NOISE) {
            uncategorized.push_back(std::move(point));
            continue;
        }

        if (point->clusterID >= *maximalId) {
            *maximalId = point->clusterID;
        }

        std::string label = std::to_string(point->clusterID);
        float cos = -1;

        std::map<std::string, std::unique_ptr<ValueBase>> returnLabelsParams;
        returnLabelsParams["chainDataPath"] = std::make_unique<ToDGenericValue<std::string>>(chainDataPath);
        returnLabelsParams["origFileName"] = std::make_unique<ToDGenericValue<std::string>>(origFileName);
        returnLabelsParams["imgFileName"] = std::make_unique<ToDGenericValue<std::string>>(imgFileName);
        returnLabelsParams["label"] = std::make_unique<ToDGenericValue<std::string>>(label);
        returnLabelsParams["cos"] = std::make_unique<ToDGenericValue<float>>(cos);
        UpdateReturnLabels(returnLabelsParams, filesToLabelsMap, point);
    }

    return uncategorized;
}

void FewShotPredefinedCategories::SaveLabelToJson(const std::string& chainDataPath, const std::string& imgFileName,
                                                  const std::vector<std::tuple<std::string, std::string, float>>& vec)
{
    MDAlbum albumConf;
    albumConf.SetPaths(chainDataPath + "/json", chainDataPath + "/schema.json", chainDataPath + "/output");
    albumConf.SetcolumnsToRead({"image_filename"});
    albumConf.SetMaxImageSize(Conf::GetInstance().GetMaximumImageSize() * ONE_MILION);

    int index = FileHelper::GetInstance().GetJsonIndex(chainDataPath, imgFileName);
    albumConf.SetIdToRead(index);
    std::unique_ptr<MindDataAdapter> mdAdapter = std::make_unique<MindDataAdapter>(albumConf);

    MDRow row;
    int success = mdAdapter->GetNext(row);
    row.labels.clear();
    if (success >= 0) {
        for (auto tuple : vec) {
            row.labels.push_back(std::get<1>(tuple));
        }
        row.updatedColumns = {"label"};
        mdAdapter->UpdateRow(&row);
    }
}

void FewShotPredefinedCategories::UpdateReturnLabels(
    std::map<std::string, std::unique_ptr<ValueBase>>& returnLabelsParams,
    std::map<std::string, std::vector<std::tuple<std::string, std::string, float>>> *filesToLabelsMap,
    std::unique_ptr<Point> &point)
{
    const std::string& chainDataPath = GENERIC_VAL(returnLabelsParams["chainDataPath"], std::string);
    const std::string& origFileName = GENERIC_VAL(returnLabelsParams["origFileName"], std::string);
    const std::string& imgFileName = GENERIC_VAL(returnLabelsParams["imgFileName"], std::string);
    const std::string& label = GENERIC_VAL(returnLabelsParams["label"], std::string);
    float cos = GENERIC_VAL(returnLabelsParams["cos"], float);

    std::vector<std::string> historicalLabels = GetLabel(chainDataPath, imgFileName);
    if (historicalLabels.empty()) {
        UpdateFileToLabelsMap(imgFileName, filesToLabelsMap, "", label, cos);
        SaveLabelToJson(chainDataPath, imgFileName, (*filesToLabelsMap)[imgFileName]);
        return;
    }

    if (historicalLabels.size() > point->faceNumber && historicalLabels[point->faceNumber] != label) {
        if (filesToLabelsMap->find(imgFileName) != filesToLabelsMap->end()) {
            std::vector<std::tuple<std::string, std::string, float>>& vec = (*filesToLabelsMap)[imgFileName];
            auto& tuple = vec[point->faceNumber];
            std::get<0>(tuple) = historicalLabels[point->faceNumber];
            std::get<1>(tuple) = label;
            std::get<2>(tuple) = cos;
            SaveLabelToJson(chainDataPath, imgFileName, vec);
        } else {
            std::vector<std::tuple<std::string, std::string, float>> vec;
            for (int i = 0; i < historicalLabels.size(); i++) {
                if (i == point->faceNumber) {
                    UpdateFileToLabelsMap(imgFileName, filesToLabelsMap, historicalLabels[i], label, cos);
                    vec.emplace_back(historicalLabels[i], label, cos);
                } else {
                    UpdateFileToLabelsMap(imgFileName, filesToLabelsMap, "", historicalLabels[i], cos);
                    vec.emplace_back("", historicalLabels[i], cos);
                }
            }

            SaveLabelToJson(chainDataPath, imgFileName, vec);
        }
    } else if (historicalLabels.size() <= point->faceNumber || origFileName == imgFileName) {
        UpdateFileToLabelsMap(imgFileName, filesToLabelsMap, "", label, cos);
        SaveLabelToJson(chainDataPath, imgFileName, (*filesToLabelsMap)[imgFileName]);
    }
}

std::vector<std::string> FewShotPredefinedCategories::GetLabel(const std::string& chainDataPath,
                                                               const std::string& imgFileName)
{
    MDAlbum albumConf;
    albumConf.SetPaths(chainDataPath + "/json", chainDataPath + "/schema.json", chainDataPath + "/output");
    albumConf.SetcolumnsToRead({"image_filename", "label"});
    albumConf.SetMaxImageSize(Conf::GetInstance().GetMaximumImageSize() * ONE_MILION);
    int index = FileHelper::GetInstance().GetJsonIndex(chainDataPath, imgFileName);
    albumConf.SetIdToRead(index);
    std::unique_ptr<MindDataAdapter> mdAdapter = std::make_unique<MindDataAdapter>(albumConf);

    MDRow row;
    int success = mdAdapter->GetNext(row);
    if (success >= 0 && !row.labels.empty()) {
        return row.labels;
    }

    std::vector<std::string> vec;
    vec.clear();
    return vec;
}

void FewShotPredefinedCategories::PopulatePointsForDBScan(int index) const
{
    std::string chainDataPath = GetChainDataPath();
    MDAlbum albumConf;
    albumConf.SetPaths(chainDataPath + "/json", chainDataPath + "/schema.json", chainDataPath + "/output");
    albumConf.SetcolumnsToRead({"image_filename", "_embedding", "_faceFileNames", "_faceEmbeddings", "_noOfFaces",
        "label", "_imageQualities"});

    albumConf.SetMaxImageSize(Conf::GetInstance().GetMaximumImageSize() * ONE_MILION);

    if (index > -1) {
        albumConf.SetIdToRead(index);
    }

    std::unique_ptr<MindDataAdapter> mdAdapterFullScan = std::make_unique<MindDataAdapter>(albumConf);

    MDRow row;
    int success = mdAdapterFullScan->GetNext(row);
    float maxDistance = -2;

    while (success >= 0) {
        if ((std::find(row.labels.begin(), row.labels.end(), BIG_IMAGE) != row.labels.end())
            || (std::find(row.labels.begin(), row.labels.end(), WRONG_IMAGE) != row.labels.end())) {
            success = mdAdapterFullScan->GetNext(row);
            continue;
        }

        if (!row.labels.empty() && row.labels[0] == "unlabeld") {
            row.labels.clear();
        }

        if (row.noOfFaces > 0) {
            int faceIdx = 0;
            for (int j = 0; j < row.noOfFaces; j++) {
                if (row.faceFileNames[j].empty()) {
                    continue;
                }

                if (row.imageQualities[j] > LOW_QUALITY_THRESHOLD) {
                    __android_log_print(ANDROID_LOG_DEBUG, TAG,
                                        "Attention: Image: %s FaceId: %d skipped due to "
                                        "low quality of %f",
                                        row.imageFileName.c_str(), j, row.imageQualities[j]);
                    continue;
                }

                std::unique_ptr<Point> point = std::make_unique<Point>();
                point->imgFileName = row.imageFileName;
                for (int k = 0; k < FE_OUTPUT_LENGTH; k++) {
                    point->embedding.push_back(row.faceEmbeddings[j * FE_OUTPUT_LENGTH + k]);
                }

                point->clusterID = UNCLASSIFIED;
                point->faceNumber = faceIdx;
                point->distance = maxDistance;
                DBScan::GetInstance().AddPoint(std::move(point));
                faceIdx++;
            }
        }

        success = mdAdapterFullScan->GetNext(row);
    }
}

void FewShotPredefinedCategories::RemoveDuplicateLabels(
    std::map<std::string, std::vector<std::tuple<std::string, std::string, float>>> *filesToLabelsMap)
{
    for (auto item : *filesToLabelsMap) {
        auto& vec = item.second;
        std::vector<std::string> cache;
        std::vector<int> indicesToDelete;
        int index = 0;
        for (auto v : vec) {
            if (cache.empty() || std::find(cache.begin(), cache.end(), std::get<1>(v)) == cache.end()) {
                cache.push_back(std::get<1>(v));
            } else {
                indicesToDelete.push_back(index);
            }
            index++;
        }

        int start = indicesToDelete.size();
        for (int i = start - 1; i >= 0; i--) {
            vec.erase(vec.begin() + indicesToDelete[i]);
        }

        (*filesToLabelsMap)[item.first] = vec;
    }
}
