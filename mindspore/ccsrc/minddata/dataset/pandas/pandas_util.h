/**
 *  * Copyright 2020 Huawei Technologies Co., Ltd
 *   *
 *    * Licensed under the Apache License, Version 2.0 (the "License");
 *     * you may not use this file except in compliance with the License.
 *      * You may obtain a copy of the License at
 *       *
 *        * http://www.apache.org/licenses/LICENSE-2.0
 *         *
 *          * Unless required by applicable law or agreed to in writing, software
 *           * distributed under the License is distributed on an "AS IS" BASIS,
 *            * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 *             * See the License for the specific language governing permissions and
 *              * limitations under the License.
 *               */
#ifndef MINDSPORE_CCSRC_MINDDATA_DATASET_PANDAS_PANDASUTIL_H_
#define MINDSPORE_CCSRC_MINDDATA_DATASET_PANDAS_PANDASUTIL_H_
#include <iostream>
#include <memory>
#include <fstream>
#include <vector>
#include <string>
#include <assert.h>
#include <cmath> // for ceil
#include <stdlib.h> // for strtol

using namespace std;

namespace mindspore::dataset {

class PandasUtil{
  public:
    static vector<long> read_csv_offset(string filename, int num_parallel);

};
}
#endif
