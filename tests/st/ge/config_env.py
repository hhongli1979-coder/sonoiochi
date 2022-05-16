import os
os.environ['MS_ENABLE_GE'] = "1"


def del_env():
    del os.environ['MS_ENABLE_GE']
