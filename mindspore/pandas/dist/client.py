import ray
import mindspore.pandas.dist.coordinator as co


class Client:
    def __init__(self, plan, debug, pr_stats, pr_details):
        self.plan = plan
        self.debug = debug
        self.pr_stats = pr_stats
        self.pr_details = pr_details
        
        if not ray.is_initialized():
            #ray.init(num_cpus=6, log_to_driver=True, local_mode=True) # for debug
            ray.init()


    def run(self):
        coordinator = co.CoordinatorActor.remote(self.plan, self.debug, self.pr_stats, self.pr_details)
        result = ray.get(coordinator.run.remote())
        return result
