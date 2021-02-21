/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2020-2020. All rights reserved.
 */

#ifndef TOD_CORE_TODAPI_H_
#define TOD_CORE_TODAPI_H_

#include <list>
#include <map>
#include <string>

#include "../../include/rapidjson/document.h"
#include "Algorithms/Embeddings.h"
#include "Algorithms/FaceDetection.h"
#include "Algorithms/FaceEmbedding.h"
#include "Algorithms/FewShotPredefinedCategories.h"
#include "Algorithms/ToDAlgorithm.h"
#include "Core/Common.h"
#include "Statistics.h"

class ToDAPI {
public:
    static bool Init();

    bool CreateChain(const std::string& chainName);
    bool AddTodAlgorithm(const std::string& chainName, std::unique_ptr<ToDAlgorithm>& todAlgorithm);

    std::vector<ToDResults *> Execute(const std::string& chainName, const std::string& folder,
                                                              const std::string& filename);

    static bool Reset();
    static ToDResults* GetResult(
            std::map<std::string, std::list<std::unique_ptr<ImageItem>>> modelOutput, std::string key);

private:
    std::map<std::string, std::list<std::unique_ptr<ToDAlgorithm>>> chains;
};

#endif  // TOD_CORE_TODAPI_H_
