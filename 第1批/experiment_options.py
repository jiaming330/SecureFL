"""Validated experiment options applied to the existing trainer."""
def options(algorithm, mode, percent, dataset):
    if algorithm not in ("plain", "full", "sparse", "ef", "def", "adaptive"):
        raise ValueError("未知算法")
    if mode not in ("plain","ckks","pqc") or (algorithm=="plain")!=(mode=="plain") or (algorithm=="full" and mode!="ckks"):
        raise ValueError("所选算法不支持此安全模式")
    if algorithm=="adaptive" and dataset not in ("cifar10_full","fashion_full"):
        raise ValueError("公共验证反馈仅支持完整 CIFAR-10 与 Fashion-MNIST")
    if type(percent)!=int or percent not in (10,20,30,50,100):
        raise ValueError("保留比例无效")
    return dict(algorithm=algorithm,mode=mode,percent=100 if algorithm in ("plain","full") else 20 if algorithm=="adaptive" else percent)

def apply(cfg, exp):
    algo=exp["algorithm"]
    cfg["sparsification"]["keep_ratio"]=exp["percent"]/100
    if algo!="def":
        cfg.pop("defa_fl",None)
    if exp["mode"]!="pqc":
        cfg.pop("research_transport",None)
    if algo in ("full","plain"):
        cfg.pop("public_coordinates",None)
        return "fedavg"
    if algo=="adaptive":
        cfg["dataset"]["name"]={"fashion_full":"Fashion-MNIST","cifar10_full":"CIFAR-10"}[cfg["dataset"]["name"]]
        cfg["public_coordinates"]["kind"]="filter_uniform"
        cfg["research_protocol"]["evaluate_test_at_end"]=False
        cfg["competition_public_budget"]=dict(version=1,feedback="public_benchmark_validation_loss",min_packs=3,
            initial_packs=6,max_packs=6,warmup_rounds=1,improvement_patience=1,improve_fraction=.01,degrade_fraction=.02)
    return "balanced" if algo=="sparse" else "balanced_ef"
