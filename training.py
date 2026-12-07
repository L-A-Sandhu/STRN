from dataclasses import asdict

import numpy as np

from corrective_teacher import diagnostic_split, normalizers
from curriculum_difficulty import build_ranking
from hybrid_fit import fit_progressive
from hybrid_teacher import StageCorrector
from model_loader import load_model as original_builder
from progressive_schedule import ProgressivePolicy
from Temporal_Bundle_Model import build_model, copy_retained_weights
from training_pipeline import arrays, atomic_json, batches, graph_steps, read_json, test_inference


def train(base, site):
    from pathlib import Path

    family = "lstm_attention"
    variant = "proposed"
    mode = "corrective"
    cfg = read_json(base / "config.json")
    selection = base / "studies" / site / family / "best_params.json"
    if not selection.exists():
        selection = Path(__file__).resolve().parent / "tpe" / site / "best_params.json"
    params = read_json(selection)["parameters"]
    data = arrays(base, site)
    folder = base / "trained" / site / "backbone"
    folder.mkdir(parents=True, exist_ok=True)
    policy = ProgressivePolicy(
        seed=cfg["seed"], initial_lr=cfg["final_lr"], lr_factor=cfg["lr_factor"],
        min_lr=cfg["min_lr"], final_max_epochs=cfg["final_epochs"],
        start_percent=10, final_patience=cfg["final_patience"],
    )
    configuration = dict(site=site, family=family, variant=variant, parameters=params,
                         protocol=cfg, training_schedule=asdict(policy),
                         scaler=read_json(base / "data" / site / "scaler.json"))
    config_path = folder / "configuration.json"
    if config_path.exists() and read_json(config_path) != configuration:
        raise ValueError("Existing training directory has different settings.")
    atomic_json(config_path, configuration)
    origins = np.load(base / "data" / site / "train_origins.npy")
    ranked = build_ranking(data["X_train"], data["Y_train"], origins, cfg["seed"])
    practice, quiz, _ = diagnostic_split(origins)
    corrector = StageCorrector(mode, len(data["X_train"]), quiz,
                               normalizers(data["Y_train"]), cfg["seed"])
    evaluator=None
    def assessment(model,subset):
        ids=subset[np.linspace(0,len(subset)-1,min(256,len(subset)),dtype=int)]
        total=0.;count=0
        for x,y,w,n in batches(data["X_train"],data["Y_train"],cfg["batch_size"],ids):
            total+=float(evaluator(x,y,w))*n;count+=n
        mse=total/count;ref=float(np.mean(ranked["reference_mse"][ids]))
        return dict(mse=mse,reference_mse=ref,ratio=mse/max(ref,1e-12))
    def builder():
        options=dict(input_shape=(96,6),horizon=12,**params,memory=cfg["memory"],
            scales=cfg["scales"],checkpoint_steps=cfg["checkpoint_steps"],seed=cfg["seed"],
            learning_rate=cfg["final_lr"],jit_compile=cfg["jit_compile"])
        model=build_model(family,**options)
        fresh_reference=original_builder("proposed_"+family,**options)
        copy_retained_weights(fresh_reference,model)
        for layer in model.layers:
            source=fresh_reference.get_layer(layer.name)
            if hasattr(layer,"seed_generator") and hasattr(source,"seed_generator"):
                layer.seed_generator.state.assign(source.seed_generator.state)
        del fresh_reference
        return model
    def callbacks(model,ctrl):
        nonlocal evaluator
        train,evaluate=graph_steps(model)
        evaluator=evaluate
        import tensorflow as tf
        from itertools import chain
        @tf.function(jit_compile=True,reduce_retracing=True)
        def predict(x):return model(x,training=False)
        def infer(ids):
            chunks=[]
            for x,y,w,n in batches(data["X_train"],data["Y_train"],cfg["batch_size"],ids):chunks.append(np.asarray(predict(x))[:n])
            return np.concatenate(chunks)
        def train_epoch(order,report):
            subset=np.sort(order)
            if ctrl.percent<100:
                if ctrl.needs_refresh(subset):
                    ctrl.plan(subset,data["Y_train"][quiz],infer(quiz),data["Y_train"][subset],infer(subset))
                extra=ctrl.extras(subset)
            else:
                ctrl.current=None;extra=np.empty(0,dtype=int)
            extra_order=np.random.default_rng(cfg["seed"]+100000+ctrl.epoch).permutation(extra)
            steps=int(np.ceil(len(order)/cfg["batch_size"])+np.ceil(len(extra)/cfg["batch_size"]))
            report(step=0,steps=steps,**ctrl.summary())
            streams=chain(batches(data["X_train"],data["Y_train"],cfg["batch_size"],order),batches(data["X_train"],data["Y_train"],cfg["batch_size"],extra_order))
            total=0.;count=0
            for step,(x,y,w,n) in enumerate(streams,1):
                loss=float(train(x,y,w))
                if not np.isfinite(loss):raise FloatingPointError("Nonfinite training loss")
                total+=loss*n;count+=n
                report(step=step,steps=steps,train_loss=total/count,**ctrl.summary())
            return total/count
        def validate():
            total=0.;count=0
            for x,y,w,n in batches(data["X_valid"],data["Y_valid"],cfg["batch_size"]):
                total+=float(evaluate(x,y,w))*n;count+=n
            return total/count
        return train_epoch,validate
    model,info=fit_progressive(folder,builder,callbacks,len(data["X_train"]),len(data["X_valid"]),policy,
        ranking=ranked["order"],assessment=assessment,practice_pool=practice,corrector=corrector)
    result=test_inference(base,site,family,variant,model,folder)
    result.update(model_design="compact_temporal_bundle",training_schedule="difficulty_plus_stage_practice",practice_mode=mode,checkpoint_selection="best_full_data_validation")
    atomic_json(folder/"metrics.json",result)
