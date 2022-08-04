# Copyright 2021-2022 Huawei Technologies Co., Ltd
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
functions = "pandas"
mode = "lazy"
runtime = "dist"            #dist or local
process_mode = "stream"      #batch or stream
backend = "python"
concurrency = "ray"
partition_shape = (2, 1)
debug_mode = True
# auto deploy datasystem services, please set DATASYSTEM_PATH
deploy_datasystem = True
mblock_size = 1
num_op_actors = 16
use_shuffle_actor = True

stream_parallelism = 3
