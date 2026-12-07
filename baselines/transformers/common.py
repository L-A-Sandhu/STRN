import hashlib,json,os,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parent
PACKAGE=ROOT
sys.path.insert(0,str(PACKAGE/'vendor'))
MODELS=('iTransformer','PatchTST','TimeXer','Crossformer')
def read(p,default=None):
    p=Path(p)
    return json.loads(p.read_text()) if p.exists() else default
def write(p,value):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_name(p.name+'.tmp.'+str(os.getpid()))
    tmp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n');os.replace(tmp,p)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def suggest(trial,name):
    p=dict(d_model=trial.suggest_categorical('d_model',[32,64,128,256,512]),
           n_heads=trial.suggest_categorical('n_heads',[2,4,8]),
           e_layers=trial.suggest_categorical('e_layers',[1,2]),
           d_ff_ratio=trial.suggest_categorical('d_ff_ratio',[2,4]),
           dropout=trial.suggest_float('dropout',0.,.7))
    p['d_ff']=p['d_model']*p['d_ff_ratio']
    p['activation']=trial.suggest_categorical('activation',['relu','gelu']) if name!='Crossformer' else 'gelu'
    if name=='PatchTST':
        pair=trial.suggest_categorical('patch_pair',['8_4','12_6','16_8','24_12'])
        p['patch_len'],p['stride']=map(int,pair.split('_'))
    if name=='TimeXer':
        p['patch_len']=trial.suggest_categorical('patch_len',[8,12,16,24])
    if name=='Crossformer':
        p['seg_len']=trial.suggest_categorical('seg_len',[2,3,6])
        p['win_size']=trial.suggest_categorical('win_size',[2,4])
        p['factor']=trial.suggest_categorical('factor',[3,5])
    return p
def configure():
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
    import random,numpy as np,torch
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    torch.use_deterministic_algorithms(True)
    random.seed(77);np.random.seed(77);torch.manual_seed(77)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(77)
        torch.cuda.set_per_process_memory_fraction(float(os.environ.get('BASELINE_GPU_FRACTION','.43')))
def build(name,p):
    import importlib
    from types import SimpleNamespace
    fields=dict(task_name='long_term_forecast',seq_len=96,pred_len=12,label_len=12,
        enc_in=6,dec_in=6,c_out=6,output_attention=False,embed='timeF',freq='h',
        features='MS' if name=='TimeXer' else 'M',use_norm=True,
        no_skip=False,no_zero_norm=False,fuse_decoder=False,decoder_type='conv2d',
        d_layers=1,moving_avg=25,individual=False,num_class=2,distil=True,
        d_model=64,n_heads=4,e_layers=1,d_ff=256,dropout=.1,activation='gelu',
        factor=5,seg_len=12,win_size=2,patch_len=12,stride=6)
    fields.update({k:v for k,v in p.items() if k!='d_ff_ratio'})
    cfg=SimpleNamespace(**fields)
    module=importlib.import_module('models.'+name)
    core=module.Model(cfg,patch_len=cfg.patch_len,stride=cfg.stride) if name=='PatchTST' else module.Model(cfg)
    return TargetForecast(core,name)
import torch
class TargetForecast(torch.nn.Module):
    def __init__(self,core,name):super().__init__();self.core=core;self.name=name
    def forward(self,x):
        y=self.core(x,None,None,None)
        if isinstance(y,tuple):y=y[0]
        if y.ndim!=3 or y.shape[1]!=12:raise RuntimeError(f'Bad output shape {y.shape}')
        if y.shape[2]==1:return y[:,:,0]
        if y.shape[2]!=6:raise RuntimeError('Unexpected target channels')
        return y[:,:,5]
def source_hashes():
    files=sorted(PACKAGE.glob('*.py'))+sorted((PACKAGE/'vendor').rglob('*.py'))
    return {str(p.relative_to(ROOT)):sha(p) for p in files}
