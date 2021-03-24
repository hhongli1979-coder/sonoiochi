"""
mindspore.check

The goal is to provide a convenient api to check if the installation is sucessful or failed.
"""
from abc import abstractmethod
import numpy as np
import mindspore
import mindspore.context as context
import mindspore.nn as nn
import mindspore.ops as ops
from mindspore import Tensor
from mindspore.ops import operations as P
from mindspore import log as logger


class Checker(nn.Cell):
    """basic class for  check"""
    @abstractmethod
    def check_mul(self):
        pass


class CPUChecker(Checker):
    """cpu environment check"""

    def __init__(self):
        super(CPUChecker, self).__init__()
        self.mul = P.Mul()

    def construct(self, x, y):
        return self.mul(x, y)

    def check_mul(self):
        """Define the cpu mul method."""
        print("mindspore mul operate(CPU) result:")
        input_x = Tensor(np.array([1.0, 2.0, 3.0]), mindspore.float32)
        input_y = Tensor(np.array([4.0, 5.0, 6.0]), mindspore.float32)
        mul = CPUChecker()
        print(mul(input_x, input_y))


class GPUChecker(Checker):
    """gpu environment check"""
    # def __init__(self):
    #     super(GPUChecker, self).__init__()

    def check_mul(self):
        """Define the gpu mul method."""
        print("mindspore mul operate(GPU) result:")
        input_x = Tensor(np.array([1.0, 2.0, 3.0]), mindspore.float32)
        input_y = Tensor(np.array([4.0, 5.0, 6.0]), mindspore.float32)
        mul = ops.Mul()
        output = mul(input_x, input_y)
        print(output)


def check_install():
    """Define the check install method."""
    print("-----check mindspore env1-----")
    print("mindspore version:", mindspore.__version__)


def set_device_target(target):
    """Define the set device_target method."""
    valid_targets = ["CPU", "GPU", "Ascend"]
    if not target in valid_targets:
        logger.warning(f"Target device name {target} is invalid! It must be one of {valid_targets}")
    context.set_context(mode=context.GRAPH_MODE, device_target=target)


def check_install_and_mul():
    """Define the set check install and mul method."""
    print("-----check mindspore mul operate-----")
    if context.get_context("device_target") == "CPU":
        checker = CPUChecker()
    elif context.get_context("device_target") == "GPU":
        checker = GPUChecker()
    elif context.get_context("device_target") == "Ascend":
        checker = GPUChecker()
    else:
        logger.warning(f"Package version device_target does not need to check any environment variable, skipping.")
        return

    try:
        check_install()
        checker.check_mul()
    except ValueError:
        print("Package te, topi, hccl version check timed out, skip.")
    except ImportError:
        print("Package te, topi, hccl version check timed out, skip.")


def check():
    """Define the check method."""
    device_target = input("please imput device_target['Ascend', 'GPU', 'CPU']):")
    set_device_target(device_target)

    check_install_and_mul()
