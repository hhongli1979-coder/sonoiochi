

__all__ = ['MsTensorPy']

from mindspore._c_expression import MsTensor

class MsTensorPy(MsTensor):
    def debug(self):
        print("debug in MsTensorPy")
