

class ModelCompression(object):
    def __init__(self):
        dosomething
    def apply(self, net, policies):
        for (auto policy: policies) {
            policy.apply(net)
        }
        return net, callback

class Model(object):
    def __init__(self, net):
        dosomething
    def train(self, epoches, callbacks):
        return model


class Policy(object):
    def __init__(self, type, id):
        dosometime
    def apply(self, net):
        for (auto algo : self.algos) {
            algo.apply(net)
        }
        return net, callback
    def add_algo(self, policy, epochs=None, starting_epoch=None, ending_epoch=None, frequency=1):

class Algo(object):
    def __init__(self):
        dosomething
    def apply(self, net):
        dotransform
        return net, callback
