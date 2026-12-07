from dataclasses import dataclass,asdict
import math
import numpy as np

@dataclass(frozen=True)
class ProgressivePolicy:
    seed:int=77
    start_percent:int=10
    increment_percent:int=10
    growth_patience:int=3
    lr_patience:int=3
    final_patience:int=10
    initial_lr:float=1e-4
    lr_factor:float=.2
    min_lr:float=1e-6
    final_max_epochs:int=500
    def __post_init__(self):
        if not 0<self.start_percent<=100 or self.increment_percent<=0:raise ValueError("Invalid data fractions")
        if min(self.growth_patience,self.lr_patience,self.final_patience,self.final_max_epochs)<1:raise ValueError("Patience/epochs must be positive")
        if not 0<self.min_lr<=self.initial_lr or not 0<self.lr_factor<1:raise ValueError("Invalid learning-rate settings")

class ProgressiveSchedule:
    def __init__(self,policy=ProgressivePolicy()):
        self.policy=policy
        self.percent=policy.start_percent
        self.epoch=0;self.stage_epoch=0;self.full_epochs=0
        self.stage_best=None;self.stage_bad=0
        self.global_best=None;self.global_best_epoch=0
        self.final_best=None;self.final_best_epoch=0;self.final_bad=0;self.lr_bad=0
        self.learning_rate=policy.initial_lr;self.stopped=False
        self.stage_records=[]

    def observe(self,value):
        value=float(value)
        if not math.isfinite(value):raise ValueError("Nonfinite validation loss")
        if self.stopped:raise RuntimeError("Schedule already finished")
        p=self.policy;used=self.percent
        self.epoch+=1;self.stage_epoch+=1
        event={"epoch":self.epoch,"training_percent":used,"stage_epoch":self.stage_epoch,
               "stage_improved":False,"final_improved":False,"increase_data":False,
               "reduce_lr":False,"stop":False}
        if self.global_best is None or value<self.global_best:
            self.global_best=value;self.global_best_epoch=self.epoch
        if self.stage_best is None or value<self.stage_best:
            self.stage_best=value;self.stage_bad=0;event["stage_improved"]=True
        else:self.stage_bad+=1
        event["stage_best"]=self.stage_best;event["stage_bad_epochs"]=self.stage_bad
        if used<100:
            if self.stage_bad>=p.growth_patience:
                self.stage_records.append({"training_percent":used,"epochs":self.stage_epoch,
                    "best_validation_mse":self.stage_best,"ending_global_epoch":self.epoch})
                self.percent=min(100,used+p.increment_percent)
                self.stage_epoch=0;self.stage_best=None;self.stage_bad=0
                # Full-data controls start fresh; weights/Adam are NOT reset.
                self.final_bad=0;self.lr_bad=0
                event["increase_data"]=True
        else:
            self.full_epochs+=1
            if self.final_best is None or value<self.final_best:
                self.final_best=value;self.final_best_epoch=self.epoch
                self.final_bad=0;self.lr_bad=0;event["final_improved"]=True
            else:self.final_bad+=1;self.lr_bad+=1
            if self.lr_bad>=p.lr_patience:
                new=max(p.min_lr,self.learning_rate*p.lr_factor)
                event["reduce_lr"]=new<self.learning_rate
                self.learning_rate=new;self.lr_bad=0
            if self.final_bad>=p.final_patience or self.full_epochs>=p.final_max_epochs:
                self.stopped=True;event["stop"]=True
                self.stage_records.append({"training_percent":100,"epochs":self.stage_epoch,
                    "best_validation_mse":self.final_best,"ending_global_epoch":self.epoch})
        event.update(next_training_percent=self.percent,full_data_epochs=self.full_epochs,
          best_epoch=self.final_best_epoch or self.global_best_epoch,
          final_bad_epochs=self.final_bad,lr_bad_epochs=self.lr_bad,
          learning_rate=self.learning_rate)
        return event

    def state_dict(self):
        return {"policy":asdict(self.policy),**{k:v for k,v in self.__dict__.items() if k!="policy"}}

    @classmethod
    def from_state(cls,state):
        obj=cls(ProgressivePolicy(**state["policy"]))
        for k,v in state.items():
            if k!="policy":setattr(obj,k,v)
        return obj

def nested_training_indices(sample_count,percent,seed=77):
    if sample_count<1 or not 0<percent<=100:raise ValueError("Invalid subset request")
    order=np.random.default_rng(seed).permutation(sample_count)
    # Integer arithmetic avoids 30% unexpectedly rounding beyond its intended ceiling.
    count=min(sample_count,max(1,(sample_count*int(percent)+99)//100))
    return np.sort(order[:count])
