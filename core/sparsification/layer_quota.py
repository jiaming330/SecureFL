"""Public fixed layer quotas and known sampling controls, not a new algorithm."""
import numpy as np


def _integer(value, name, minimum=0):
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < minimum:
        raise ValueError(f'{name} must be an integer >= {minimum}')
    return int(value)


def layer_body_quotas(layer_ranges, body_length, body_budget):
    """Largest remainders with exact integers; ties follow flatten order.

    Return (name, clipped_start, clipped_end, quota), including zero-body
    tail tensors. Parameter slices must be a contiguous, named partition.
    """
    body_length=_integer(body_length,'body_length',1)
    body_budget=_integer(body_budget,'body_budget')
    if body_budget > body_length:
        raise ValueError('Body budget exceeds available coordinates')
    cursor=0;names=set();parts=[]
    for name,start,end in layer_ranges:
        start=_integer(start,'layer start');end=_integer(end,'layer end')
        if not isinstance(name,str) or not name or name in names or start!=cursor or end<=start:
            raise ValueError('Layer slices must be unique, nonempty and contiguous from zero')
        names.add(name);cursor=end
        parts.append((name,min(start,body_length),min(end,body_length)))
    if cursor<body_length:
        raise ValueError('Layer slices do not cover the entire body')
    sizes=[end-start for _,start,end in parts]
    quotients=[n*body_budget//body_length for n in sizes]
    remainders=[n*body_budget%body_length for n in sizes]
    left=body_budget-sum(quotients)
    order=sorted(range(len(parts)),key=lambda i:(-remainders[i],i))
    for i in order[:left]:quotients[i]+=1
    assert sum(quotients)==body_budget and all(0<=q<=n for q,n in zip(quotients,sizes))
    return [(*part,q) for part,q in zip(parts,quotients)]


def cyclic_window_indices(length, quota, start):
    """Canonical indices of a wrapping window with a given (public) origin."""
    length=_integer(length,'length',1);quota=_integer(quota,'quota');start=_integer(start,'start')
    if quota>length or start>=length:
        raise ValueError('Invalid window quota or starting coordinate')
    return np.sort((np.arange(quota,dtype=np.int64)+start)%length)


def sample_layer_body(quotas,kind,schedule_seed,round_index):
    if kind not in {'layer_uniform','layer_window'}:
        raise ValueError('Unknown fixed-quota sampling law')
    schedule_seed=_integer(schedule_seed,'schedule_seed');round_index=_integer(round_index,'round_index',1)
    selected=[]
    for layer_index,(_,start,end,quota) in enumerate(quotas):
        size=end-start
        if quota==0:
            continue
        if quota==size:
            local=np.arange(size,dtype=np.int64)
        else:
            # Both laws use public streams isolated by layer and round.
            rng=np.random.default_rng(np.random.SeedSequence([schedule_seed,round_index,24,layer_index]))
            local=(np.sort(rng.choice(size,quota,replace=False)) if kind=='layer_uniform'
                   else cyclic_window_indices(size,quota,int(rng.integers(size))))
        selected.append(local+start)
    return np.concatenate(selected).astype(np.int64) if selected else np.empty(0,dtype=np.int64)
