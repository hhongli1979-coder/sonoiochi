import os
os.environ['MS_ENABLE_GE'] = "1"
os.environ['MS_GE_TRAIN'] = "0"


def del_env():
    del os.environ['MS_ENABLE_GE']
    del os.environ['MS_GE_TRAIN']
