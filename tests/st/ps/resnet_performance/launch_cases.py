# This python script is used to launch different cases of ps to compare the performance.

import os
import pytest


return_code = os.system(
    "cd scripts && bash run_parameter_server_train_gpu.sh /home/SoftAndLib/cifar10/cifar-10-batches-bin ../config/resnet50_imagenet2012_config.yaml 111"
)
if return_code != 0:
    os.system(f"echo '\n**************** Worker Log ****************'")
    os.system(f"grep -E 'ERROR|Error|error' ./scripts/worker*/worker*.log")
    os.system(f"echo '\n**************** Server Log ****************'")
    os.system(f"grep -E 'ERROR|Error|error' ./scripts/server*/server*.log")
    os.system(f"echo '\n**************** Scheduler Log ****************'")
    os.system(f"grep -E 'ERROR|Error|error' ./scripts/sched/sched.log")
    assert return_code == 0
else:
    os.system("cat ./scripts/worker*/worker*.log | grep 'step time'")