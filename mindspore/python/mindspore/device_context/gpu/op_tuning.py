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

"""Op tuning interfaces."""

from mindspore._c_expression import GPUOpTuningConf
from mindspore.device_manager import _check_runtime_conf_env_valid

def conv_fprop_algo(mode):
    """
    Specifies convolution forward algorithm

    Args:
        - mode (str): The operator conv fprop algo, should be one of "normal", "performance", "implicit_gemm",
          "implicit_precomp_gemm", "gemm", "direct", "fft", "fft_tiling", "winograd" or "winograd_nonfused".
        For detailed information, please refer to `NVIDA cuDNN
        <https://docs.nvidia.com/deeplearning/cudnn/latest/api/cudnn-cnn-library.html>`_ .
          Default value: ``normal``.

    Examples:
        >>> import mindspore as ms
        >>> ms.device_context.gpu.op_tuning.conv_fprop_algo("performance")
    """
    _check_runtime_conf_env_valid()
    conv_fprop_algo_mode = ["normal", "performance", "implicit_gemm", "precomp_gemm", "gemm", "direct",
                            "fft", "fft_tiling", "winograd", "winograd_nonfused"]

    if GPUOpTuningConf.get_instance().is_conv_fprop_algo_configured():
        raise RuntimeError("The 'mindspore.device_context.gpu.op_tuning.conv_fprop_algo' can not be set repeatedly.")

    if mode in conv_fprop_algo_mode:
        GPUOpTuningConf.get_instance().set_conv_fprop_algo(mode)
    else:
        raise ValueError(
            f"For 'mindspore.device_context.gpu.op_tuning.conv_fprop_algo', the argument must be in "
            f"{conv_fprop_algo_mode} but got {mode}."
        )

def conv_wgrad_algo(mode):
    """
    Specifies convolution filter grad algorithm

    Args:
        - mode (str): The operator conv wgrad algo, should be one of "normal", "performance", "algo_0",
          "algo_1", "fft", "algo_3" or "fft_tiling".
        For detailed information, please refer to `NVIDA cuDNN
        <https://docs.nvidia.com/deeplearning/cudnn/latest/api/cudnn-cnn-library.html>`_ .
          Default value: ``normal``.

    Examples:
        >>> import mindspore as ms
        >>> ms.device_context.gpu.op_tuning.conv_wgrad_algo("performance")
    """
    _check_runtime_conf_env_valid()
    conv_wgrad_algo_mode = ["normal", "performance", "algo_0", "algo_1", "fft", "algo_3",
                            "fft_tiling", "winograd_nonfused"]

    if GPUOpTuningConf.get_instance().is_conv_wgrad_algo_configured():
        raise RuntimeError("The 'mindspore.device_context.gpu.op_tuning.conv_wgrad_algo' can not be set repeatedly.")

    if mode in conv_wgrad_algo_mode:
        GPUOpTuningConf.get_instance().set_conv_wgrad_algo(mode)
    else:
        raise ValueError(
            f"For 'mindspore.device_context.gpu.op_tuning.conv_wgrad_algo', the argument must be in "
            f"{conv_wgrad_algo_mode} but got {mode}."
        )


def conv_dgrad_algo(mode):
    """
    Specifies convolution data grad algorithm

    Args:
        - mode (str): The operator conv fprop algo, should be one of "normal", "performance", "algo_0",
          "algo_1", "fft", "fft_tiling", "winograd" or "winograd_nonfused".
        For detailed information, please refer to `NVIDA cuDNN
        <https://docs.nvidia.com/deeplearning/cudnn/latest/api/cudnn-cnn-library.html>`_ .
          Default value: ``normal``.

    Examples:
        >>> import mindspore as ms
        >>> ms.device_context.gpu.op_tuning.conv_dgrad_algo("performance")
    """
    _check_runtime_conf_env_valid()
    conv_dgrad_algo_mode = ["normal", "performance", "algo_0", "algo_1", "fft", "fft_tiling",
                            "winograd", "winograd_nonfused"]

    if GPUOpTuningConf.get_instance().is_conv_dgrad_algo_configured():
        raise RuntimeError("The 'mindspore.device_context.gpu.op_tuning.conv_fprop_algo' can not be set repeatedly.")

    if mode in conv_dgrad_algo_mode:
        GPUOpTuningConf.get_instance().set_conv_dgrad_algo(mode)
    else:
        raise ValueError(
            f"For 'mindspore.device_context.gpu.op_tuning.conv_dgrad_algo', the argument must be in "
            f"{conv_dgrad_algo_mode} but got {mode}."
        )
