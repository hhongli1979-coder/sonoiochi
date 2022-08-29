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
##note this should always be dist
runtime = "dist"            #dist or local
backend = "python"
concurrency = "ray"
partition_shape = (2,1)
debug_mode = True
# auto deploy datasystem services, please set DATASYSTEM_PATH
deploy_datasystem = True
mblock_size = 1
num_op_actors = 16
use_shuffle_actor = True

##New configs for lazy mode
#process_mode = "batch"      #batch or stream
process_mode = "stream"      #batch or stream
stream_parallelism = 3     # this is how many workers per task chain
ops_per_chain = 100   # limit on # ops per task chain
stream_repartition = False # repartition on the columns
stream_graph_partitioning = 'none'

#stream_graph_partitioning = 'longest_path'
