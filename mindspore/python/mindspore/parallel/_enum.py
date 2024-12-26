from enum import Enum
class SearchMode(Enum):
    SHARDING_PROPAGATION = "sharding_propagation"
    RECURSIVE_PROGRAMING = "recursive_programming"
    DYNAMIC_PROGRAMMING = "dynamic_programming"

class DataStrategy(Enum):
    FULL_BATCH = "full_batch"
    DATA_PARALLEL = "data_parallel"
