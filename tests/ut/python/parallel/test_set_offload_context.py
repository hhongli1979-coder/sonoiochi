# Copyright 2023 Huawei Technologies Co., Ltd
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


from mindspore.parallel._offload_context import offload_context


context = offload_context()


def test_set_offload_context():
    """
    Feature: configuration of offload .
    Description: offloadContext configuration test case.
    Expectation: assert ok.
    """
    assert not context.get_enable_offload()
    assert context.get_offload_param == "cpu"
    assert context.get_enable_aio
    offload_context().set_enable_offload(True)
    enable_offload = context.get_enable_offload()
    assert enable_offload
