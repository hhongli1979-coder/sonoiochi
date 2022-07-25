import ray
import mindspore.pandas.dist.coordinator as co


class Client:
    def __init__(self, workspace, plan, debug, pr_stats, pr_details):
        self.ws = workspace
        self.plan = plan
        self.debug = debug
        self.pr_stats = pr_stats
        self.pr_details = pr_details
        
        if not ray.is_initialized():
            ray.init(num_cpus=1, log_to_driver=True) # for debug
            #ray.init()


    def run(self):
        coordinator = co.CoordinatorActor.remote(self.ws, self.plan, self.debug, self.pr_stats, self.pr_details)
        result = ray.get(coordinator.run.remote())
        return result
