"""Run the public-data competition preset using the existing SCU3 trainer."""
from pathlib import Path
import hashlib
import json
import sys
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT/'core'))
import numpy as np
import torch
from fl import trainer
from utils.reproducibility import apply_policy
from local_datasets import lookup, configure
from workspace import validate_rounds
from experiment_options import options, apply
from board_observations import event
from models import build_model

def main(out, rounds, secure, selection=None, experiment=None):
    validate_rounds(rounds)
    entry, source = lookup(selection["id"] if selection else "fashion")
    raw = source.read_bytes()
    if (selection and entry != selection) or hashlib.sha256(raw).hexdigest()!=entry["sha256"]:
        raise ValueError("数据集与启动时登记的信息不一致，请重新核对。")
    cfg = json.loads((ROOT/'config.json').read_text(encoding='utf8'))
    configure(cfg,entry)
    cfg['training']['rounds'] = rounds
    cfg['research_protocol']['expected_resume_cohorts'] = [[0,1,2] for _ in range(rounds)]
    cfg['logging'] = dict(result_dir=str(out), experiment_name='field', short_tag=True, attempt_id=out.name)
    exp=experiment or options('def','pqc' if secure else 'ckks',20,entry['id'])
    method=apply(cfg,exp)
    profile = apply_policy(cfg['execution_policy'], 'cpu')
    import io
    with np.load(io.BytesIO(raw), allow_pickle=False) as bundle:
        def tensors(prefix):
            data=torch.from_numpy(bundle[prefix+"images"])
            data=data.permute(0,3,1,2) if data.ndim==4 else data.unsqueeze(1)
            data=data.float().div_(255)
            if entry["id"]=="cifar10_full":
                data.sub_(torch.tensor([.4914,.4822,.4465]).view(3,1,1)).div_(torch.tensor([.2470,.2435,.2616]).view(3,1,1))
            elif entry["id"] in ("fashion","fashion_full"):
                data.sub_(.2860).div_(.3530)
            elif entry["id"]=="mnist_full":
                data.sub_(.1307).div_(.3081)
            labels=torch.from_numpy(bundle[prefix+"labels"]).long()
            dataset=torch.utils.data.TensorDataset(data,labels)
            dataset.targets=labels
            return dataset
        dataset=tensors("")
        test_set=tensors("test_") if entry.get("test") else None
    x,y=dataset.tensors
    event(out, "数据读取", f"已校验 {entry['samples']} 个样本，{entry['classes']} 个类别")
    event(out, "输入预处理", f"已转换为 float32 输入张量，形状 {tuple(x.shape)}")
    trainer.load_dataset = lambda *args, **kwargs: (dataset, test_set, entry["classes"])
    identity = dict(attempt=out.name, preset=cfg, samples_sha256=entry["sha256"])
    event(out, "本地训练", f"开始 {rounds} 轮联合训练")
    frame = trainer.run_experiment(cfg, method=method, use_ckks=exp['mode']!='plain', use_pqc=secure,
        checkpoint_dir=str(out), checkpoint_identity=identity, execution_profile=profile)
    evidence = []
    for _, row in frame.iterrows():
        record = json.loads(row.secure_transport_record_json) if secure else {'message_receipts': []}
        messages = [{k:m.get(k) for k in ('message_type','client_id','session_id','serialized_bytes')} for m in record['message_receipts']]
        evidence.append(dict(round=int(row['round']), accuracy=float(row.test_accuracy)*100, verified=int(row.pqc_verified_uploads),
            bytes=int(row.round_application_serialized_bytes), messages=messages))
    model = out/'model_final.pt'
    with np.load(out/'data_indices.npz',allow_pickle=False) as indices:
        counts=[len(indices['client_'+str(i)]) for i in range(3)]
        validation = torch.from_numpy(indices['validation_indices'].copy()).long()
    final = torch.load(model, map_location="cpu", weights_only=True)
    classifier = build_model(final["model"], num_classes=entry["classes"])
    classifier.load_state_dict(final["global_state"], strict=True)
    classifier.eval()
    matrix = torch.zeros((entry["classes"],entry["classes"]),dtype=torch.long)
    with torch.inference_mode():
        for batch in validation.split(cfg["training"]["batch_size"]):
            predicted = classifier(x[batch]).argmax(dim=1)
            cells = y[batch]*entry["classes"] + predicted
            matrix += torch.bincount(cells,minlength=matrix.numel()).reshape_as(matrix)
    if len(validation)!=entry["validation"] or abs(100*matrix.trace().item()/len(validation)-evidence[-1]["accuracy"])>1e-5:
        raise ValueError("验证集混淆矩阵与训练器末轮精度不符")
    event(out, "模型评估", f"用最终模型复算 {len(validation)} 个验证样本，已核对末轮精度")
    assert len(evidence)==rounds and all(r['verified']==(3 if secure else 0) for r in evidence) and sum(counts)==entry["samples"]-entry["validation"]
    result=dict(mode=exp["mode"],experiment=exp,method=method,run=out.name, counts=counts, rounds=evidence, model_bytes=model.stat().st_size, sha256=hashlib.sha256(model.read_bytes()).hexdigest())
    if test_set is not None:
        if exp["algorithm"]=="adaptive":
            from fl.metrics import evaluate
            score=evaluate(classifier,test_set,cfg["training"]["batch_size"],"cpu")["test_accuracy"]
        else:
            score=float(frame.iloc[-1]["heldout_test_accuracy_final"])
        result["official_test"]=dict(samples=len(test_set),accuracy_pct=score*100)
    result["dataset"]=entry
    result["evaluation"]=dict(split="validation", counts=matrix.tolist(), samples=len(validation))
    (out/'result.json').write_text(json.dumps(result, allow_nan=False), encoding='utf8')

if __name__=='__main__':
    main(Path(sys.argv[1]).resolve(), int(sys.argv[2]),sys.argv[3]=="pqc")


