import hashlib
import numpy as np
from corrective_teacher import ERROR_NAMES,error_features

class StageCorrector:
    def __init__(self,mode,sample_count,quiz,scale,seed=77):
        if mode not in ("corrective","random","none"):raise ValueError(mode)
        self.mode=mode;self.sample_count=sample_count;self.quiz=np.asarray(quiz)
        self.scale=np.asarray(scale);self.seed=seed
        self.epoch=0;self.percent=10;self.initial=None;self.exposure=np.zeros(sample_count,dtype=int)
        self.current=None;self.lessons=[]
    @staticmethod
    def fingerprint(ids):return hashlib.sha256(np.sort(ids).astype(np.int64).tobytes()).hexdigest()
    def needs_refresh(self,subset):
        return (self.current is None or self.current["percent"]!=self.percent
                or self.epoch-self.current["epoch"]>=3
                or self.current["subset_sha256"]!=self.fingerprint(subset))
    def plan(self,subset,quiz_y,quiz_pred,practice_y,practice_pred):
        subset=np.asarray(subset)
        if self.percent==100:
            self.current=None;return np.empty(0,dtype=int)
        scores=error_features(quiz_y,quiz_pred,self.scale).mean(0)
        if self.initial is None:self.initial=np.maximum(scores,1e-4)
        relative=scores/self.initial;number=len(self.lessons)+1
        target=int(np.argmax(relative+np.roll(np.arange(4)*1e-12,number-1)))
        rng=np.random.default_rng(self.seed+1000*number)
        n=len(subset);extra_n=int(np.ceil(.25*n)) if self.mode!="none" else 0
        if extra_n:
            score=error_features(practice_y,practice_pred,self.scale)[:,target]
            pool=np.arange(n) if self.mode=="random" else np.argsort(score,kind="stable")[-max(extra_n,int(np.ceil(.5*n))):]
            weights=1/(1+self.exposure[subset[pool]]);weights/=weights.sum()
            extra=np.sort(subset[rng.choice(pool,size=extra_n,replace=False,p=weights)])
            self.exposure[extra]+=1
        else:extra=np.empty(0,dtype=int)
        self.current=dict(round=number,epoch=self.epoch,percent=self.percent,
            target=ERROR_NAMES[target],relative_to_initial=relative.tolist(),quiz_errors=scores.tolist(),
            extra_indices=extra.tolist(),subset_sha256=self.fingerprint(subset))
        self.lessons.append(self.current.copy())
        return extra
    def extras(self,subset):
        if self.percent==100:return np.empty(0,dtype=int)
        if self.current is None or self.current["subset_sha256"]!=self.fingerprint(subset):
            raise RuntimeError("Teacher plan does not match active difficulty stage")
        extra=np.asarray(self.current["extra_indices"],dtype=int)
        if not set(extra)<=set(subset) or set(extra)&set(self.quiz):
            raise RuntimeError("Corrective practice escaped the eligible stage")
        return extra
    def summary(self):
        if self.percent==100:return dict(extra_samples=0,lesson=None,target=None)
        return dict(extra_samples=len(self.current["extra_indices"]),lesson=self.current["round"],
                    target=self.current["target"],relative_to_initial=self.current["relative_to_initial"])
    def state_dict(self):
        return dict(mode=self.mode,sample_count=self.sample_count,quiz=self.quiz.tolist(),scale=self.scale.tolist(),
            seed=self.seed,epoch=self.epoch,percent=self.percent,initial=None if self.initial is None else self.initial.tolist(),
            exposure=self.exposure.tolist(),current=self.current,lessons=self.lessons)
    def restore(self,s):
        if (s["mode"]!=self.mode or s["sample_count"]!=self.sample_count or s["seed"]!=self.seed
            or s["quiz"]!=self.quiz.tolist() or s["scale"]!=self.scale.tolist()):
            raise RuntimeError("Teacher configuration changed")
        self.epoch=s["epoch"];self.percent=s["percent"]
        self.initial=None if s["initial"] is None else np.asarray(s["initial"])
        self.exposure=np.asarray(s["exposure"]);self.current=s["current"];self.lessons=s["lessons"]
