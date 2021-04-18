"""
mindspore.check

The goal is to provide a convenient api to check if the installation is successful or failed.
"""
from abc import abstractmethod
from importlib import import_module
import numpy as np


try:
    ms = import_module("mindspore")
    logger = import_module("mindspore.log")
except ModuleNotFoundError:
    ms = None


def _check_mul():
    """Define the mul method."""
    logger.info("mindspore mul operate result:")
    input_x = ms.Tensor(np.array([1.0, 2.0, 3.0]), ms.float32)
    input_y = ms.Tensor(np.array([4.0, 5.0, 6.0]), ms.float32)
    mul = ms.ops.Mul()
    output = mul(input_x, input_y)
    print(output)
    logger.info("mindshare installation is successful!")


def _check_install():
    """Define the check install method."""
    logger.info("mindspore version:", ms.__version__)


def check():
    """
    Define the check function.
    Examples:
        mindspore.check()
        mindspore version:__version__
        mindspore mul operate result:
        mindshare installation is successful! or mindspore installation failed!
    """
    try:
        _check_install()
        _check_mul()
    except ValueError:
        logger.warning("mindspore installation failed!")