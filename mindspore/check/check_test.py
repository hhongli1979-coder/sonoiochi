import numpy as np
from importlib import import_module

def check_install():
    try:
        mp = import_module("mindspore")
        print("mindspore version:", mp.__version__)

    except ModuleNotFoundError:
        mp = None

def set_device_target(target):
    """Define the set device_target method."""
    try:
        mp = import_module("mindspore")
        valid_targets = ["CPU", "GPU", "Ascend"]
        if not target in valid_targets:
            raise ValueError(f"Target device name {target} is invalid! It must be one of {valid_targets}")
        mp.context.set_context(mode=mp.context.GRAPH_MODE, device_target=target)
    except ModuleNotFoundError:
        mp = None

def check_install_and_mul():
    try:
        mp = import_module("mindspore")
        if mp.context.get_context("device_target") == "GPU":
            print("mindspore mul operate(GPU) result:")
            input_x = mp.Tensor(np.array([1.0, 2.0, 3.0]), mp.float32)
            input_y = mp.Tensor(np.array([4.0, 5.0, 6.0]), mp.float32)
            mul = mp.ops.Mul()
            output = mul(input_x, input_y)
            print(output)
        elif mp.context.get_context("device_target") == "CPU":
            print("mindspore mul operate(CPU) result:")
            mul = mp.ops.operations.Mul()
            input_x = mp.Tensor(np.array([1.0, 2.0, 3.0]), mp.float32)
            input_y = mp.Tensor(np.array([4.0, 5.0, 6.0]), mp.float32)
            output = mul(input_x, input_y)
            print(output)
        else:
            mp.log(f"Package version device_target does not need to check any environment variable, skipping.")
            return
    except ModuleNotFoundError:
        mp = None

def check():
    """Define the check method."""
    check_install()
    device_target = input("please imput device_target['Ascend', 'GPU', 'CPU']):")
    set_device_target(device_target)
    check_install_and_mul()