#export PYTHONPATH=mindspore_dir
#cp ./build/mindspore/mindspore/ccsrc/minddata/dataset/_c_dbg_services.cpython-37m-x86_64-linux-gnu.so ./mindspore/
import dbg_services as d
a = d.DbgServices("/home/adel/")
print("Debug Services Version is ", a.version)
ret = a.initialize()
print(ret)
param1 = d.Parameter("param1", False, 1.0, True, 2.0)
param2 = d.Parameter("param2", True, 3.0, False, 4.0)
ret = a.add_watchpoint(1, {"node1" : [1, 2], "node2": [3, 4]}, [("my1", False), ("my2", True)], [param1.instance, param2.instance])
print(ret)
ret = a.check_watchpoints(2)
print(ret)
ret = a.remove_watchpoint(1)
print(ret)
info1 = d.TensorInfo("node1", 1, 2, 3)
info2 = d.TensorInfo("node2", 4, 5, 6)
ret = a.read_tensors([info1.instance, info2.instance])
print(ret)
