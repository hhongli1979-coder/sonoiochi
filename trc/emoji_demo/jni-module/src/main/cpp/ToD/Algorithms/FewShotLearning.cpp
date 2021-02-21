/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2020-2020. All rights reserved.
 */

#include "FewShotLearning.h"

std::vector<float> FewShotLearning::SumEmbeddings(const std::string& datasetPath,
                                                  const std::vector<std::string>& filenames)
{
    MDAlbum fewShotAlbumConf;
    fewShotAlbumConf.SetPaths(datasetPath + "/json", datasetPath + "/schema.json", datasetPath + "/output");
    fewShotAlbumConf.SetcolumnsToRead({"image_filename", "_embedding"});
    std::unique_ptr<MindDataAdapter> mdAdapter = std::make_unique<MindDataAdapter>(fewShotAlbumConf);
    MDRow row;
    std::vector<float> centroidSum = {};
    int outputLength = 0;

    int success = mdAdapter->GetNext(row);
    while (success == 0) {
        std::string filename = row.imageFileName;
        if (std::find(filenames.begin(), filenames.end(), filename) != filenames.end()) {
            std::vector<float> embeddings = row.embeddings;
            outputLength = embeddings.size();
            if (centroidSum.empty()) {
                centroidSum.assign(outputLength, 0);
            }

            int index = 0;
            for (auto val : embeddings) {
                centroidSum[index++] += val;
            }
        }

        success = mdAdapter->GetNext(row);
    }

    for (int j = 0; j < outputLength; j++) {
        centroidSum[j] /= static_cast<float>(filenames.size());
    }

    return centroidSum;
}
