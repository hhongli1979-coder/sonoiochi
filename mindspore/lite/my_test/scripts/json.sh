#!/usr/bin/env bash

project_dir=/mnt/data/workspace/OpenAI/Huawei/mindspore
model_name=ssd
model_name=model_hebing_3branch

echo "${project_dir}/third_party/flatbuffers/build/flatc --json --strict-json --defaults-json --unknown-json ${project_dir}/mindspore/lite/schema/model.fbs --raw-binary -- ${project_dir}/mindspore/lite/my_test/models/${model_name}"
${project_dir}/third_party/flatbuffers/build/flatc --json --strict-json --defaults-json --unknown-json ${project_dir}/mindspore/lite/schema/model.fbs --raw-binary -- ${project_dir}/mindspore/lite/my_test/models/${model_name}.ms
python ${project_dir}/mindspore/lite/my_test/pettyjson.py -i ${project_dir}/mindspore/lite/my_test/${model_name}.json -o ${project_dir}/mindspore/lite/my_test/models/${model_name}.json --d false
rm -rf ${project_dir}/mindspore/lite/my_test/${model_name}.json
