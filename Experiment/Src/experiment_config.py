from typing import Any

ACTIVATIONS=["tanh","sigmoid","softsign","relu","leaky_relu","elu","gelu","swish","mish","softplus","linear"]
UNITS=[16,32,64,128,256,512]
ATTENTION_UNITS=[8,16,32,64,128,256,512]
SETTINGS=dict(data_protocol_version=2,window_alignment="shared_00_12_hour_grid",seed=77,trials=20,tuning_epochs=15,tuning_patience=3,tuning_lr=1e-4,
 final_epochs=500,final_patience=12,final_lr=1e-4,lr_patience=3,lr_factor=.2,min_lr=1e-6,
 batch_size=256,lookback=96,horizon=12,stride=12,margin=.1,memory=96,scales=[2,8,24,48],
 precision="float32",tf32=False,jit_compile=True,checkpoint_steps=8,gpu_memory_mb=10000,tuning_workers=2,
 concurrency="Two standard TPE workers per site on GPU0; sequential final fits",
 final_normalization="per_site_training_minmax",leaky_relu_slope=.1)
MODELS=("standard_lstm_attention","proposed_lstm_attention","standard_lstm","proposed_lstm")
FAMILIES=("lstm_attention","lstm")
SPACE={"layers":[1,2],"units_per_layer":UNITS,"candidate_activation_per_layer":ACTIVATIONS,
 "state_activation_per_layer":ACTIVATIONS,"gate_activation_per_layer":["sigmoid","hard_sigmoid"],
 "head_dropout":{"low":0.0,"high":0.7,"continuous":True},
 "attention_units":ATTENTION_UNITS,"attention_score":["bahdanau","luong"],
 "attention_energy_activation":ACTIVATIONS,"attention_fusion_activation":ACTIVATIONS}
def suggest(trial,family) -> dict[str, Any]:
 layers=trial.suggest_categorical("layers",[1,2])
 result={"layers":layers,"units":[],"candidate_activation":[],"state_activation":[],"gate_activation":[]}
 for i in range(layers):
  result["units"].append(trial.suggest_categorical(f"units_{i+1}",UNITS))
  result["candidate_activation"].append(trial.suggest_categorical(f"candidate_activation_{i+1}",ACTIVATIONS))
  result["state_activation"].append(trial.suggest_categorical(f"state_activation_{i+1}",ACTIVATIONS))
  result["gate_activation"].append(trial.suggest_categorical(f"gate_activation_{i+1}",["sigmoid","hard_sigmoid"]))
 result["head_dropout"]=trial.suggest_float("head_dropout",0.,.7)
 if family=="lstm_attention":
  result["attention_units"]=trial.suggest_categorical("attention_units",ATTENTION_UNITS)
  score=trial.suggest_categorical("attention_score",["bahdanau","luong"])
  result["attention_score"]=score
  # Luong scores are linear: no unused score-activation parameter.
  result["attention_energy_activation"]=trial.suggest_categorical("attention_energy_activation",ACTIVATIONS) if score=="bahdanau" else "linear"
  result["attention_fusion_activation"]=trial.suggest_categorical("attention_fusion_activation",ACTIVATIONS)
 return result
