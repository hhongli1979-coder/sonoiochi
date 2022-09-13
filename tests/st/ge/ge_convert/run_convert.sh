#!/bin/bash
# Copyright 2022 Huawei Technologies Co., Ltd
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
BASE_PATH=$(cd "$(dirname $0)"; pwd)
case_name=$1
rm -rf ${BASE_PATH}/${case_name:?}
mkdir ${BASE_PATH}/${case_name}
export PYTHONPATH=${BASE_PATH}/:$PYTHONPATH
export MS_ENABLE_GE=1
export MS_GE_TRAIN=1
unset SLOG_PRINT_TO_STDOUT
cd ${BASE_PATH}/${case_name}
echo "start run case ${case_name} with ge backend"
env > env.log
pytest -sv ../run_convert.py::${case_name} > ${case_name}.log 2>&1 &
process_pid=`echo $!`
wait ${process_pid}
status=`echo $?`
if [ "${status}" != "0" ]; then
    echo "[ERROR] test convert case with ge backend failed. status: ${status}"
    exit 1
else
    echo "[INFO] test convert case with ge backend success."
fi

unset MS_ENABLE_GE
unset MS_GE_TRAIN
exit 0
