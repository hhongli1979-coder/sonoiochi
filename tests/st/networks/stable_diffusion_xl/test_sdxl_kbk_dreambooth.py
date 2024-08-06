import os

import pytest

from tests.st.networks.stable_diffusion_xl.core import run_sdxl
from tests.st.networks.stable_diffusion_xl.utils import init_path


@pytest.mark.level1
@pytest.mark.platform_arm_ascend910b_training
@pytest.mark.env_onecard
def test_sdxl_kbk_dreambooth_1p():
    """
    Feature: Stable diffusion XL GE vanilla 1p test
    Description: Test Stable diffusion sdxl 1p overfit training
    Expectation: No exception.
    """
    path_dict = init_path()
    path_dict['work_dir'] = os.path.join(path_dict['work_root'], 'kbk_dreambooth')
    path_dict['train_config'] = os.path.join(path_dict['workspace'], "stable_diffusion_xl/configs/training",
                                             "sd_xl_base_finetune_dreambooth_lora_910b.yaml")
    run_sdxl(path_dict, finetune_type=2, kbk=True)


if __name__ == "__main__":
    test_sdxl_kbk_dreambooth_1p()
