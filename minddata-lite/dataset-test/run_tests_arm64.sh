#!/bin/bash
# Copyright 2019 Huawei Technologies Co., Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ============================================================================

set -e

CUR_DIR=$(dirname "$(readlink -f "$0")")
echo "$CUR_DIR"
DOTEST_DIR="$CUR_DIR"
export MSLOG=2

# for Android, print logs in terminal
export MSLOG_with_stdout="1"
export LD_LIBRARY_PATH="$CUR_DIR/lib"

if [ $# -gt 0 ]; then 
  ./dataset-test --gtest_filter=$1
else
  ./dataset-test
fi
if [ $? -ne 0 ]; then
    echo "run ./dataset-test failed !"
    exit 1
fi
