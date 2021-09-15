# Copyright 2021 Huawei Technologies Co., Ltd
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
# matlab source:
# https://github.com/hellbell/ADNet/blob/master/utils/get_benchmark_path.m
import os


def get_benchmark_path(bench_name):
    assert bench_name in ['vot15', 'vot14', 'vot13']
    if not os.path.exists('/cache/data/vot2015'):
        if bench_name == 'vot15':
            video_path = 'datasets/data/vot15'
        elif bench_name == 'vot14':
            video_path = 'datasets/data/vot14'
        else:  # elif bench_name == 'vot13'
            video_path = 'datasets/data/vot13'
    else:
        if bench_name == 'vot15':
            video_path = '/cache/data/vot2015'
        elif bench_name == 'vot14':
            video_path = '/cache/data/vot2014'
        else: # elif bench_name == 'vot13'
            video_path = '/cache/data/vot13'

    return video_path
