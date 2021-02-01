#export PYTHONPATH=mindspore_dir
import dbg_services as d
a = d.DbgServices("/home/jtzanaka/e2e_dumpfiles_reduced/dump_20210128")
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
info1 = d.TensorInfo("Default/network-WithLossCell/_backbone-AlexNet/conv3-Conv2d/Conv2D-op107", 0, 8, 5)
info2 = d.TensorInfo("Default/network-WithLossCell/_backbone-AlexNet/conv3-Conv2d/Cast-op106", 0, 8, 5)
ret = a.read_tensors([info1.instance, info2.instance])
print(ret)

