/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2020-2020. All rights reserved.
 */

#ifndef TOD_ALGORITHMS_FEWSHOTPREDEFINEDCATEGORIES_H
#define TOD_ALGORITHMS_FEWSHOTPREDEFINEDCATEGORIES_H

#include <map>
#include <memory>
#include <regex>
#include <sstream>
#include <string>
#include <tuple>
#include <vector>

#include "Core/CategoryHelper.h"
#include "DBScan.h"
#include "FaceEmbedding.h"
#include "FewShotLearning.h"

static const int LOW_QUALITY_THRESHOLD = 60;

class FewShotPredefinedCategories : public FewShotLearning {
public:
    ToDResults* EvalLoop(std::string folder, std::string filename) override
    {
        // Do nothing
        return nullptr;
    };

    void TrainLoop(std::string folder, std::string filename) override
    {
        // Do nothing
    }

    ToDResults* Calc(std::string folder, std::string filename) override;

    explicit FewShotPredefinedCategories(ToDConf *inConf);

    ~FewShotPredefinedCategories() = default;

private:
    struct HandleNewImageParams {
        std::string folder {};
        std::string filename {};
        bool isFaceChain = false;
        std::unique_ptr<MindDataAdapter> *mdAdapter = nullptr;
        std::string imgFileName {};
    };

    void ParseDBScanResults(
        std::map<std::string, std::vector<std::tuple<std::string, std::string, float>>> *filesToLabelsMap,
        std::string chainDataPath, std::string folder, std::string filename) const;

    std::vector<std::vector<float>> centroids;
    std::vector<int> quantities;
    std::vector<float> thresholds;
    std::vector<std::string> labels;

    static void UpdateFileToLabelsMap(
        const std::string& imgFileName,
        std::map<std::string, std::vector<std::tuple<std::string, std::string, float>>> *filesToLabelsMap,
        const std::string& previousLabel, const std::string& label, float cos);

    static std::vector<std::string> GetLabel(const std::string& chainDataPath, const std::string& imgFileName);

    static void UpdateReturnLabels(std::map<std::string, std::unique_ptr<ValueBase>>& returnLabelsParams,
        std::map<std::string, std::vector<std::tuple<std::string, std::string, float>>> *filesToLabelsMap,
        std::unique_ptr<Point> &point);

    static void SaveLabelToJson(const std::string& chainDataPath, const std::string& imgFileName,
                                const std::vector<std::tuple<std::string, std::string, float>>& vec);

    void PopulatePointsForDBScan(int index) const;

    static void RemoveDuplicateLabels(
        std::map<std::string, std::vector<std::tuple<std::string, std::string, float>>> *filesToLabelsMap);

    std::vector<std::unique_ptr<Point>> HandleCategorizedFaces(const std::string &origFileName,
        std::map<std::string, std::vector<std::tuple<std::string, std::string, float>>> *filesToLabelsMap,
        const std::string &chainDataPath, int *maximalId) const;

    void HandleUnCategorizedFaces(const std::string &origFileName, int maximalId,
        const std::vector<std::unique_ptr<Point>> &uncategorized,
        std::map<std::string, std::vector<std::tuple<std::string, std::string, float>>> *filesToLabelsMap,
        const std::string &chainDataPath) const;

    bool
    RunMainLoop(const std::string &folder, const std::string &filename,
        std::map<std::string, std::vector<std::tuple<std::string, std::string, float>>> *filesToLabelsMap,
        int index) const;

    bool CheckMDErrors(
            std::map<std::string, std::vector<std::tuple<std::string, std::string, float>>> *filesToLabelsMap,
            const MDRow &row, int success, const std::string &imgFileName) const;

    void HandleEvents(MDRow *row,
                      std::map<std::string, std::vector<std::tuple<std::string, std::string, float>>> *filesToLabelsMap,
                      const std::string &imgFileName) const;

    void HandleNewImages(const struct HandleNewImageParams *params, const std::unique_ptr<MindDataAdapter> &mdAdapter,
         std::map<std::string, std::vector<std::tuple<std::string, std::string, float>>> *filesToLabelsMap,
         MDRow *row, bool *needToParse) const;

    bool HandleExistingImages(
            std::map<std::string, std::vector<std::tuple<std::string, std::string, float>>> *filesToLabelsMap,
            bool isFaceChain, const MDRow &row, const std::string &imgFileName) const;

    std::unique_ptr<MindDataAdapter>
    InitMDAdapter(int index, const std::string &chainDataPath) const;
};

#endif  // TOD_ALGORITHMS_FEWSHOTPREDEFINEDCATEGORIES_H
