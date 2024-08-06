import os
import pytest

from core import run_sd2


@pytest.mark.level1
@pytest.mark.platform_arm_ascend910b_training
@pytest.mark.env_onecard
def test_sd2_dvm_lora_1p():
    """
    Feature: Stable diffusion 2.0 1p dvm vanilla test
    Description: Test Stable diffusion 2.0 1p dvm vanilla overfit training, check the compile time and infer result
    Expectation: No exception.
    """
    print("=====runs lora DVM=====")
    os.environ["GRAPH_OP_RUN"] = "1"
    os.environ["ENABLE_GRAPH_KERNEL"] = "1"

    run_sd2(lora=True)
    os.environ["GRAPH_OP_RUN"] = "0"
    os.environ["ENABLE_GRAPH_KERNEL"] = "0"


if __name__ == "__main__":
    test_sd2_dvm_lora_1p()
