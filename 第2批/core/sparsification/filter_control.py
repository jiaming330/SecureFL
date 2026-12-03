"""Matched per-filter sampling controls with integer, marginal-preserving quotas."""
import numpy as np


def integer(v,name,minimum=0):
    if isinstance(v,(bool,np.bool_)) or not isinstance(v,(int,np.integer)) or v<minimum:
        raise ValueError(f'{name} must be an integer >= {minimum}')
    return int(v)


def systematic_quotas(sizes,budget,offset):
    sizes=[integer(n,'size') for n in sizes]
    budget=integer(budget,'budget');offset=integer(offset,'offset')
    total=sum(sizes)
    if total==0:
        if budget or offset:raise ValueError('Empty population requires zero budget and offset')
        return [0]*len(sizes)
    if budget>total or offset>=total:raise ValueError('Budget or offset outside population')
    output=[];cumulative=0
    for n in sizes:
        base,rem=divmod(budget*n,total)
        extra=(cumulative+rem+offset)//total-(cumulative+offset)//total
        output.append(base+extra);cumulative+=rem
    assert sum(output)==budget and all(0<=q<=n for q,n in zip(output,sizes))
    return output


def group_body(quotas,shapes):
    """Return clipped output-filter groups. Non-convolution tensors have one group."""
    result=[];cursor=0;names=set()
    for name,start,end,q in quotas:
        start=integer(start,'start');end=integer(end,'end');q=integer(q,'quota')
        if not isinstance(name,str) or not name or name in names or start!=cursor or end<start or q>end-start:
            raise ValueError('Invalid body partition')
        names.add(name);cursor=end
        if name not in shapes:raise ValueError('Missing original shape')
        shape=tuple(integer(x,'shape',1) for x in shapes[name])
        if not shape or end-start>int(np.prod(shape)):raise ValueError('Shape too small for clipped body')
        is_conv=len(shape)==4
        if is_conv:
            width=int(np.prod(shape[1:]));groups=[]
            for j in range(shape[0]):
                a=min(start+j*width,end);b=min(start+(j+1)*width,end)
                groups.append((a,b))
        else:groups=[(start,end)]
        result.append((name,start,end,q,is_conv,groups))
    return result


def filter_permutation(groups,length,seed):
    length=integer(length,'length',1);seed=integer(seed,'seed')
    p=np.arange(length,dtype=np.int64)
    for layer,(_,_,_,_,is_conv,parts) in enumerate(groups):
        if not is_conv:continue
        for index,(start,end) in enumerate(parts):
            rng=np.random.default_rng(np.random.SeedSequence([seed,29,layer,index]))
            p[start:end]=start+rng.permutation(end-start)
    return p


def sample_filter_body(quotas,shapes,kind,schedule_seed,round_index,permutation_seed=None):
    if kind not in {'filter_uniform','filter_window','filter_permuted_window'}:raise ValueError('Unknown filter control')
    seed=integer(schedule_seed,'schedule_seed');rnd=integer(round_index,'round_index',1)
    if kind=='filter_permuted_window':
        permutation_seed=integer(permutation_seed,'permutation_seed')
    elif permutation_seed is not None:raise ValueError('Unused permutation_seed is forbidden')
    groups=group_body(quotas,shapes);selected=[];allocations={}
    for layer,(name,start,end,q,is_conv,parts) in enumerate(groups):
        size=end-start
        if not is_conv:
            # All filter layouts hold bias/non-convolution selection fixed.
            rng=np.random.default_rng(np.random.SeedSequence([seed,rnd,24,layer]))
            ix=(np.arange(size) if q==size else np.sort(rng.choice(size,q,replace=False))) if q else np.empty(0,dtype=np.int64)
            selected.append(start+ix);allocations[name]=[q];continue
        rng=np.random.default_rng(np.random.SeedSequence([seed,rnd,29,layer,0]))
        offset=int(rng.integers(size)) if size else 0
        amounts=systematic_quotas([b-a for a,b in parts],q,offset)
        allocations[name]=amounts
        for index,((a,b),amount) in enumerate(zip(parts,amounts)):
            if amount==0:continue
            generator=np.random.default_rng(np.random.SeedSequence([seed,rnd,29,layer,1,index]))
            count=b-a
            if amount==count:ix=np.arange(count)
            elif kind=='filter_uniform':ix=np.sort(generator.choice(count,amount,replace=False))
            else:ix=np.sort((np.arange(amount)+int(generator.integers(count)))%count)
            if kind=='filter_permuted_window':
                perm_rng=np.random.default_rng(np.random.SeedSequence([permutation_seed,29,layer,index]))
                ix=np.sort(perm_rng.permutation(count)[ix])
            selected.append(a+ix)
    return (np.sort(np.concatenate(selected)).astype(np.int64) if selected else np.empty(0,dtype=np.int64)),allocations
