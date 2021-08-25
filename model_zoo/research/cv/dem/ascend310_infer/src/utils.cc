/**
 * Copyright 2021 Huawei Technologies Co., Ltd
 * 
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 * 
 * http://www.apache.org/licenses/LICENSE-2.0
 * 
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
#include "inc/utils.h"
#include <math.h>
#include <fstream>
#include <algorithm>
#include <iostream>

int kNNClassify(double *newInput, double (*dataSet)[1024], int *labels) {
    // (1024, ), (50， 1024), (50, )
    double squaredDiff[50][1024];
    for (int i = 0; i < 50; i++) {
        for (int j = 0; j < 1024; j++) {
            squaredDiff[i][j] = pow((newInput[j] - dataSet[i][j]), 2);
        }
    }

    double squaredDist[50];
    for (int i = 0; i < 50; i++) {
        double dsum = 0;
        for (int j = 0; j < 1024; j++) {
            dsum += squaredDiff[i][j];
        }
        squaredDist[i] = dsum;
    }

    double distance[50];
    for (int i = 0; i < 50; i++) {
        distance[i] = pow(squaredDist[i], 0.5);
    }

    double min = 1000000;
    int min_index = -1;
    for (int i = 0; i < 50; i++) {
        if (distance[i] < min) {
            min = distance[i];
            min_index = i;
        }
    }
    int voteLabel = labels[min_index];
    return voteLabel;
}

