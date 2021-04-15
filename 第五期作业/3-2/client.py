import numpy as np
from mindspore_serving.client import Client


def run_resnet50_common():
    """invoke servable resnet50 method resnet50_common"""
    client = Client("localhost", 5500, "resnet50", "resnet50_common")
    instances = []

    # instance 1
    x = "./0a.jpg"
    instances.append({"x": x})

    # instance 2
    x = "./1a.jpg"
    instances.append({"x": x})

    result = client.infer(instances)
    print(result)


def run_resnet50_cast():
    """invoke servable resnet50 method resnet50_cast"""
    client = Client("localhost", 5500, "resnet50", "resnet50_cast")
    instances = []
    x = "./1b.jpg"
    instances.append({"x": x})
    result = client.infer(instances)
    print(result)


if __name__ == '__main__':
    run_resnet50_common()
    run_resnet50_cast()
