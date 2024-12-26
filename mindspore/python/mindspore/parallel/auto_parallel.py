from mindspore.nn.cell import Cell

class AutoParallel(Cell):
    def __init__(self, network, search_mode="sharding_propagation"):
        super(AutoParallel,self).__init__()
        self.network = network
        self._parallel_mode = "semi_auto_parallel"
        self.search_mode = search_mode

    @property
    def parallel_mode(self):
        return self._parallel_mode