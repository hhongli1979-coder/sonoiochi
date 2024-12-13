import os
import mindspore as ms

def set_device():
    devcie_target = os.getenv("DEVICE_TARGET")
    device_id = os.getenv("DEVICE_ID")
    ms.set_device(devcie_target, int(device_id))
