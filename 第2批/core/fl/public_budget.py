"""Experimental public validation feedback, not a claimed novel algorithm.

One shared integer budget is chosen before the next round. Replay only uses
completed public benchmark validation losses, never private client residuals.
The policy is an engineering candidate; benefit needs a matched system study.
"""
import hashlib
import json
import math

KEYS = {'version', 'feedback', 'min_packs', 'initial_packs', 'max_packs',
        'warmup_rounds', 'improvement_patience', 'improve_fraction', 'degrade_fraction'}


def validate_policy(policy):
    if type(policy) is not dict or set(policy) != KEYS:
        raise ValueError('Public budget policy requires the declared exact schema')
    if type(policy['version']) is not int or policy['version'] != 1:
        raise ValueError('Unknown public budget policy version')
    if policy['feedback'] != 'public_benchmark_validation_loss':
        raise ValueError('Only declared public benchmark validation feedback is supported')
    for name in ('min_packs', 'initial_packs', 'max_packs', 'warmup_rounds', 'improvement_patience'):
        if type(policy[name]) is not int or policy[name] < 1:
            raise ValueError(f'{name} must be a positive integer')
    if not policy['min_packs'] <= policy['initial_packs'] <= policy['max_packs']:
        raise ValueError('Require minimum <= initial <= maximum')
    for name in ('improve_fraction', 'degrade_fraction'):
        if type(policy[name]) not in (float, int) or not math.isfinite(policy[name]) or not 0 < policy[name] < 1:
            raise ValueError(f'{name} must be a finite fraction between 0 and 1')
    return hashlib.sha256(json.dumps(policy, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def _decision(budget, action, available_rounds, digest):
    return {'public_budget_packs': budget, 'public_budget_action': action,
            'public_budget_feedback_rounds': available_rounds,
            'public_budget_policy_sha256': digest}


def choose_budget(policy, completed_logs, next_round):
    """Replay and validate recorded decisions; a changed policy cannot resume.

The decision for round t uses losses from rounds strictly before t. Improvement
streaks decrement by one pack, a loss increase increments by one, both bounded.
The selected round's decision is logged before its loss can affect the next one.
There is no accuracy guarantee, private-data privacy guarantee, or cost claim.
"""
    digest = validate_policy(policy)
    if type(next_round) is not int or next_round < 1 or type(completed_logs) is not list or len(completed_logs) != next_round - 1:
        raise ValueError('Budget replay requires the complete contiguous history')
    budget, streak, previous = policy['initial_packs'], 0, None
    action = 'initial'
    decision = _decision(budget, action, 0, digest)
    for completed, row in enumerate(completed_logs, 1):
        if type(row) is not dict or type(row.get('round')) is not int or row['round'] != completed:
            raise ValueError('Public feedback history has invalid round sequence')
        for name, value in decision.items():
            if type(row.get(name)) is not type(value) or row[name] != value:
                raise ValueError(f'Public budget history differs at round {completed}: {name}')
        if row.get('evaluation_split') != 'validation':
            raise ValueError('Test-set feedback is forbidden')
        loss = row.get('test_loss')  # Existing trainer name; evaluation_split must say validation.
        if type(loss) not in (float, int) or not math.isfinite(loss) or loss < 0:
            raise ValueError('Feedback loss must be finite and nonnegative')
        action = 'hold'
        if previous is None or completed <= policy['warmup_rounds']:
            streak, action = 0, 'warmup'
        else:
            relative = (previous - loss) / max(abs(previous), 1e-12)
            if relative <= -policy['degrade_fraction']:
                updated = min(policy['max_packs'], budget + 1)
                action = 'increase' if updated != budget else 'hold_max'
                budget, streak = updated, 0
            elif relative >= policy['improve_fraction']:
                streak += 1
                if streak >= policy['improvement_patience']:
                    updated = max(policy['min_packs'], budget - 1)
                    action = 'decrease' if updated != budget else 'hold_min'
                    budget, streak = updated, 0
                else:
                    action = 'improvement_wait'
            else:
                streak = 0
        previous = loss
        decision = _decision(budget, action, completed, digest)
    return decision


def validate_trainer_config(config, method, legacy_pqc):
    policy = config.get('competition_public_budget')
    if policy is None:
        return None
    validate_policy(policy)
    if method != 'balanced_ef' or config.get('public_coordinates', {}).get('kind') != 'filter_uniform':
        raise ValueError('Competition public budget requires standard public filter_uniform EF path')
    if legacy_pqc or config.get('support_policy') is not None:
        raise ValueError('Cannot combine public feedback with another support controller or legacy PQC')
    if config.get('sa_pef') is not None:
        raise ValueError('SA-PEF public budget integration is outside this competition candidate')
    if config.get('dataset', {}).get('name') not in {'CIFAR-10', 'Fashion-MNIST'}:
        raise ValueError('Only the declared public benchmark datasets are supported')
    protocol = config.get('research_protocol', {})
    size = protocol.get('validation_size')
    if type(size) is not int or size <= 0 or protocol.get('evaluate_test_at_end') is not False:
        raise ValueError('A separate validation split and untouched official test are required')
    return policy
