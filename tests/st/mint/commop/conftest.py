import pytest
def pytest_addoption(parser):
    """the pytest_addoption function"""
    parser.addoption("--begin_size",action = 'store',type=int, default=1024, help='begin_size')
    parser.addoption("--end_size",action = 'store',type=int, default=1024, help='end_size')
    parser.addoption("--data_type",action = 'store',default="np.float32", help='data_type')
    parser.addoption("--warmup",action = 'store',type=int, default=1, help='warmup')
    parser.addoption("--iters",action = 'store',type=int, default=20, help='iters')
    parser.addoption("--op",action = 'store', default="sum", help='op')
    parser.addoption("--profling",action = 'store', type=int, default=0, help='profling')
    parser.addoption("--ranks",action = 'store',type=int, default=8, help='ranks')

@pytest.fixture(scope='session',autouse=True)
def begin_size(request):
    return request.config.getoption("--begin_size")

@pytest.fixture(scope='session',autouse=True)
def end_size(request):
    return request.config.getoption("--end_size")

@pytest.fixture(scope='session',autouse=True)
def data_type(request):
    return request.config.getoption("--data_type")

@pytest.fixture(scope='session',autouse=True)
def warmup(request):
    return request.config.getoption("--warmup")

@pytest.fixture(scope='session',autouse=True)
def iters(request):
    return request.config.getoption("--iters")

@pytest.fixture(scope='session',autouse=True)
def op(request):
    return request.config.getoption("--op")

@pytest.fixture(scope='session',autouse=True)
def profling(request):
    return request.config.getoption("--profling")

@pytest.fixture(scope='session',autouse=True)
def ranks(request):
    return request.config.getoption("--ranks")
