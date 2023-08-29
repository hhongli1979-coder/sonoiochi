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
# ============================================================================
import os
import pytest
from mindspore import ops, Tensor, context, jit

context.set_context(mode=context.PYNATIVE_MODE)

class TestPyNativeGE:
    """Test PyNative GE"""

    @classmethod
    def setup_class(cls):
        os.environ['MS_ENABLE_GE'] = '1'
        os.environ['MS_GE_TRAIN'] = '1'
        os.environ['MS_ENABLE_REF_MODE'] = '1'
        os.environ['MS_DEV_FORCE_ACL'] = '1'

    @classmethod
    def teardown_class(cls):
        os.environ.pop('MS_DEV_FORCE_ACL')
        os.environ.pop('MS_ENABLE_REF_MODE')
        os.environ.pop('MS_GE_TRAIN')
        os.environ.pop('MS_ENABLE_GE')

    @jit
    def run_ge_graph(self, x):
        return ops.ReLU()(x)

    @pytest.mark.level0
    @pytest.mark.platform_arm_ascend_training
    @pytest.mark.platform_x86_ascend_training
    @pytest.mark.env_onecard
    def test_op_jit(self):
        """
        Feature: PyNative GE
        Description: Test PyNative GE.
        Expectation: No exception.
        """

        a = Tensor(2)
        a = a + a
        out = self.run_ge_graph(a)
        assert out == 4

        b = Tensor(4)
        b = b + b
        out = self.run_ge_graph(b)
        assert out == 8
