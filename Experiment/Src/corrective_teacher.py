from dataclasses import dataclass,asdict
import numpy as np

ERROR_NAMES=("level_amplitude","shift_correctable","ramps","late_horizon")

@dataclass(frozen=True)
class TeachingPolicy:
    seed:int=77
    rounds:int=10
    epochs_per_round:int=3
    practice_fraction:float=.5
    corrective_fraction:float=.5
    hard_pool_fraction:float=.25

def diagnostic_split(origins,blocks=5,block_size=40):
    """Fixed training-only quizzes, purged against 96h inputs and 12h outputs."""
    origins=np.asarray(origins).reshape(-1)
    if len(origins)<blocks*(block_size+20):raise ValueError("Insufficient training windows")
    pieces=np.array_split(np.arange(len(origins)),blocks);quiz=[]
    for piece in pieces:
        start=(len(piece)-block_size)//2
        quiz.extend(piece[start:start+block_size])
    quiz=np.asarray(quiz,dtype=int)
    eligible=np.ones(len(origins),dtype=bool)
    for ids in np.split(quiz,blocks):
        left=origins[ids[0]]-96;right=origins[ids[-1]]+12
        eligible &= (origins+12<=left)|(origins-96>=right)
    practice=np.flatnonzero(eligible)
    if not len(practice):raise ValueError("No practice windows after purging")
    return practice,quiz,np.flatnonzero(~eligible&~np.isin(np.arange(len(origins)),quiz))

def normalizers(y):
    y=np.asarray(y,dtype=float)
    return np.array([max(np.var(y),1e-8)]*2+
                    [max(np.mean(np.diff(y,axis=1)**2),1e-8),max(np.var(y),1e-8)])

def error_features(y,pred,scale):
    """Diagnostic proxies, not causal explanations; model's loss stays ordinary MSE."""
    y=np.asarray(y,dtype=float);pred=np.asarray(pred,dtype=float)
    if y.shape!=pred.shape or y.ndim!=2 or y.shape[1]!=12:raise ValueError("Expected matching (N,12)")
    err=pred-y
    level=(pred.mean(1)-y.mean(1))**2+(pred.std(1)-y.std(1))**2
    # Common inner 6 leads avoid changing the comparison region across lags.
    center=np.arange(3,9);zero=np.mean(err[:,center]**2,axis=1)
    shifted=np.stack([np.mean((pred[:,center+lag]-y[:,center])**2,axis=1)
                      for lag in range(-3,4)],axis=1)
    timing=np.maximum(0,zero-shifted.min(1))
    ramps=np.mean(np.diff(err,axis=1)**2,axis=1)
    late=np.mean(err[:,6:]**2,axis=1)
    return np.stack([level,timing,ramps,late],axis=1)/np.asarray(scale)

class CorrectiveTeacher:
    def __init__(self,practice,quiz,scale,mode,policy=TeachingPolicy()):
        if mode not in ("corrective","random","mse_hard"):raise ValueError(mode)
        self.practice=np.asarray(practice);self.quiz=np.asarray(quiz);self.scale=np.asarray(scale)
        self.mode=mode;self.policy=policy
        self.exposure=np.zeros(len(self.practice),dtype=int);self.initial=None;self.lessons=[]
    def lesson(self,quiz_y,quiz_pred,practice_y,practice_pred):
        scores=error_features(quiz_y,quiz_pred,self.scale).mean(0)
        if self.initial is None:self.initial=np.maximum(scores,1e-4)
        remaining=scores/self.initial
        number=len(self.lessons)+1
        # Deterministic tie break rotates across skill categories.
        target=int(np.argmax(remaining+np.roll(np.arange(4)*1e-12,number-1)))
        rng=np.random.default_rng(self.policy.seed+1000*number)
        n=len(self.practice);size=max(1,int(np.ceil(n*self.policy.practice_fraction)))
        targeted=int(size*self.policy.corrective_fraction)
        bg=size-targeted
        # Same background draw in all three modes. Different modes choose only the remainder.
        background=rng.choice(n,size=bg,replace=False)
        remaining_ids=np.setdiff1d(np.arange(n),background)
        if targeted:
            score=(error_features(practice_y,practice_pred,self.scale)[:,target]
                   if self.mode=="corrective" else np.mean((practice_y-practice_pred)**2,axis=1))
            hard=remaining_ids if self.mode=="random" else remaining_ids[np.argsort(score[remaining_ids],kind="stable")[-max(targeted,int(np.ceil(n*self.policy.hard_pool_fraction))):]]
            weight=1/(1+self.exposure[hard]);weight=weight/weight.sum()
            chosen=np.r_[background,rng.choice(hard,size=targeted,replace=False,p=weight)]
        else:chosen=background
        self.exposure[chosen]+=1
        ids=np.sort(self.practice[chosen])
        lesson=dict(round=number,target=ERROR_NAMES[target],target_index=target,
            quiz_errors=scores.tolist(),relative_to_initial=remaining.tolist(),
            practice_samples=len(ids),background_samples=bg,targeted_samples=targeted,
            indices=ids.tolist())
        self.lessons.append(lesson)
        return ids,lesson
    def state_dict(self):
        return dict(mode=self.mode,policy=asdict(self.policy),practice=self.practice.tolist(),
                    quiz=self.quiz.tolist(),scale=self.scale.tolist(),exposure=self.exposure.tolist(),
                    initial=None if self.initial is None else self.initial.tolist(),lessons=self.lessons)
    @classmethod
    def from_state(cls,s):
        obj=cls(s["practice"],s["quiz"],s["scale"],s["mode"],TeachingPolicy(**s["policy"]))
        obj.exposure=np.asarray(s["exposure"]);obj.initial=None if s["initial"] is None else np.asarray(s["initial"])
        obj.lessons=s["lessons"];return obj
