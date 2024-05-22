# Copyright 2024 Huawei Technologies Co., Ltd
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

import pytest
import os
import numpy as np
import shutil
import tempfile
import glob
import subprocess
import mindspore as ms
from mindspore import context, Tensor
from mindspore.nn import Cell
import mindspore.ops as ops
from mindspore.ops import DataType, CustomRegOp
from mindspore.ops import operations as P
from mindspore import log as logger


class AddCustomAclnnNet(Cell):
    def __init__(self, func, out_shape, bprop):
        super(AddCustomAclnnNet, self).__init__()
        aclnn_ref_info = CustomRegOp("aclnnAddCustom") \
            .input(0, "x", "required") \
            .input(1, "y", "required") \
            .output(0, "z", "required") \
            .dtype_format(DataType.F16_Default, DataType.F16_Default, DataType.F16_Default) \
            .target("Ascend") \
            .get_op_info()

        self.custom_add = ops.Custom(func, out_shape, lambda x, _: x, func_type="aot", bprop=bprop,
                                     reg_info=aclnn_ref_info)
        self.add = P.Add()
        self.sub = P.Sub()

    def construct(self, x, y, z):
        res = self.add(x, y)
        res = self.custom_add(res, y)
        res = self.sub(res, z)
        return res


class BaseNet(Cell):
    def __init__(self):
        super(BaseNet, self).__init__()
        self.add = P.Add()
        self.sub = P.Sub()

    def construct(self, x, y, z):
        res = self.add(x, y)
        res = self.add(res, y)
        res = self.sub(res, z)
        return res


class TestCase():
    def setup(self):
        self.temp_dir = tempfile.mkdtemp()
        ms_path = ms.__file__
        ms_dir_path, _ = os.path.split(ms_path)
        custom_compiler_path = os.path.join(ms_dir_path, "custom_compiler")
        dst_compiler_path = os.path.join(self.temp_dir, "custom_compiler")
        try:
            shutil.copytree(custom_compiler_path, dst_compiler_path)
        except FileExistsError:
            shutil.rmtree(dst_compiler_path)
            shutil.copytree(custom_compiler_path, dst_compiler_path)

        op_path, _ = os.path.split(__file__)
        op_host_path = os.path.join(op_path, 'op_host')
        op_kernel_path = os.path.join(op_path, 'op_kernel')
        command = [
            'cd ' + dst_compiler_path + '; python setup.py -o' + op_host_path + ' -k' + op_kernel_path]
        result = subprocess.run(command, shell=True, stderr=subprocess.STDOUT)
        run_files = glob.glob(self.temp_dir + '/custom_compiler/build_out/*.run')
        if result.returncode != 0:
            logger.error("Compile custom opp run failed with return code: {} ".format(result.returncode))
            logger.error("Error output:\n{}".format(result.stderr))
            assert False
        else:
            assert len(run_files) == 1

        self.cus_path = ""
        for root, dirs, files in os.walk(os.path.join(self.temp_dir, "custom_compiler", 'build_out')):
            if "customize" in dirs:
                self.cus_path = os.path.join(root, "customize")
                break
        if self.cus_path == "":
            assert False

        self.env_custom_name = "ASCEND_CUSTOM_OPP_PATH"
        if self.env_custom_name in os.environ:
            self.origin_custom_path = os.environ[self.env_custom_name]
        else:
            self.origin_custom_path = ""

    def teardown(self):
        shutil.rmtree(self.temp_dir)

    def _set_custom_opp_path(self):

        if self.origin_custom_path != "":
            os.environ[self.env_custom_name] = f"{self.cus_path}:{self.origin_custom_path}"
        else:
            os.environ[self.env_custom_name] = self.cus_path

    @pytest.mark.level0
    @pytest.mark.env_onecard
    @pytest.mark.platform_arm_ascend_training
    @pytest.mark.parametrize('context_mode', [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
    def test_custom_add_aclnn(self, context_mode):
        """
        Feature: Custom op testcase
        Description: test case for aclnnAddCustom op with func_type="aclnn"
        Expectation: the result match with numpy result
        """
        # TODO(jiaorui) GRAPH_OP_RUN--> JIT_LEVEL
        os.putenv('GRAPH_OP_RUN', '1')
        os.putenv('MS_ENABLE_ACLNN', '1')
        self._set_custom_opp_path()

        context.set_context(mode=context_mode, device_target="Ascend", save_graphs=False, save_graphs_path="./graphs")
        x = np.ones([8, 2048]).astype(np.float16)
        y = np.ones([8, 2048]).astype(np.float16)
        z = np.random.rand(8, 2048).astype(np.float16)
        net = AddCustomAclnnNet("aclnnAddCustom", lambda x, _: x, None)
        expect_out = x + y + y - z
        out = net(Tensor(x), Tensor(y), Tensor(z))
        assert np.allclose(out.asnumpy(), expect_out, 0.001, 0.001)

    @pytest.mark.level0
    @pytest.mark.env_onecard
    @pytest.mark.platform_arm_ascend_training
    @pytest.mark.parametrize('context_mode', [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
    def test_custom_add_aclnn_cpp_infer(self, context_mode):
        """
        Feature: Custom op testcase
        Description: test case for aclnnAddCustom op with func_type="aclnn", infer shape by cpp.
        Expectation: the result match with numpy result
        """
        # TODO(jiaorui) GRAPH_OP_RUN--> JIT_LEVEL
        os.putenv('GRAPH_OP_RUN', '1')
        os.putenv('MS_ENABLE_ACLNN', '1')

        context.set_context(mode=context_mode, device_target="Ascend", save_graphs=False, save_graphs_path="./graphs")
        x = np.ones([8, 2048]).astype(np.float16)
        y = np.ones([8, 2048]).astype(np.float16)
        z = np.random.rand(8, 2048).astype(np.float16)
        net = AddCustomAclnnNet("./infer_file/add_custom_infer.cc:aclnnAddCustom", None, None)
        expect_out = x + y + y - z
        out = net(Tensor(x), Tensor(y), Tensor(z))
        assert np.allclose(out.asnumpy(), expect_out, 0.001, 0.001)

    @pytest.mark.level0
    @pytest.mark.env_onecard
    @pytest.mark.platform_arm_ascend_training
    @pytest.mark.parametrize('context_mode', [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
    def test_custom_add_aclnn_bprop(self, context_mode):
        """
        Feature: Custom op testcase
        Description: test case for aclnnAddCustom backpropagation.
        Expectation: the result match with numpy result
        """
        # TODO(jiaorui) GRAPH_OP_RUN--> JIT_LEVEL
        os.putenv('GRAPH_OP_RUN', '1')
        os.putenv('MS_ENABLE_ACLNN', '1')

        def bprop(x, y, out, dout):
            return dout, dout

        context.set_context(mode=context_mode, device_target="Ascend", save_graphs=False, save_graphs_path="./graphs")
        x = np.ones([8, 2048]).astype(np.float16)
        y = np.ones([8, 2048]).astype(np.float16)
        z = np.random.rand(8, 2048).astype(np.float16)
        net = AddCustomAclnnNet("aclnnAddCustom", lambda x, _: x, bprop)
        base_net = BaseNet()
        dx = ops.GradOperation()(net)(Tensor(x), Tensor(y), Tensor(z))
        expect_dx = ops.GradOperation()(base_net)(Tensor(x), Tensor(y), Tensor(z))
        assert np.allclose(dx.asnumpy(), expect_dx.asnumpy(), 0.001, 0.001)
