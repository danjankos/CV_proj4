"""Exact local25 context around every qualified local3 dyadic target window."""
from fractions import Fraction
from teacher_artifixer_batch_policy import batches

POLICY='dense25_local3_v1'


def window(round_id,targets):
    assert type(round_id) is int and 1<=round_id<=6
    values=list(targets);assert len(values) in [1,3] and values==sorted(values)
    step=Fraction(1,2**round_id);ts=[Fraction(t) for t in values]
    assert all(0<t<1 and (t/step).denominator==1 for t in ts)
    if len(ts)==3:
        assert ts[1]-ts[0]==ts[2]-ts[1]==step
        left,right=ts[0]-step,ts[-1]+step;indices=[6,12,18]
    else:
        half=min(2*step,ts[0],1-ts[0]);left,right=ts[0]-half,ts[0]+half;indices=[12]
    assert 0<=left<right<=1
    frames=[left+(right-left)*Fraction(i,24) for i in range(25)]
    assert [frames[i] for i in indices]==ts and len(set(frames))==25
    if round_id==1:assert values==[.5]
    if round_id==2:assert values==[.25,.5,.75]
    return dict(context_round=round_id,context_fractions=[float(t) for t in frames],
                target_fractions=values,output_frame_indices=indices,
                context_window_bounds=[float(left),float(right)])


def validate_payload(payload):
    expected=window(payload['context_round'],payload['target_fractions'])
    assert payload['temporal_context']==POLICY
    assert all(payload[k]==v for k,v in expected.items())
    assert payload['context_from_current_GS'] and not payload['benchmark_heldout_used'] and not payload['gt_camera_used']
    assert payload['reference_ids']==payload['reference_gap'] and len(payload['reference_ids'])==2
    return expected


def validate_trace(clips,inputs,seed,rounds):
    assert 1<=rounds<=6;expected=[];targets=0
    for r in range(1,rounds+1):
        for a,b in zip(inputs[:-1],inputs[1:]):
            items=[((a,b,k/2**r),None) for k in range(1,2**r)]
            for group,noise in batches(items,seed,r,a,b):
                expected.append(([a,b],noise,window(r,[spec[2] for spec,_ in group])))
                targets+=len(group)
    assert len(clips)==len(expected),(len(clips),len(expected))
    for receipt,(gap,noise,contract) in zip(clips,expected):
        assert receipt['temporal_context']==POLICY and receipt['seed']==noise
        assert receipt['reference_gap']==receipt['reference_ids']==gap and receipt['reference_views']==2
        assert all(receipt[k]==v for k,v in contract.items())
        assert receipt['context_raw_frames']==25 and receipt['raw_targets']==len(contract['target_fractions'])
        assert receipt['full_fov'] and receipt['latent_frames']==7 and receipt['zero_text'] and receipt['steps']==4
        assert receipt['context_from_current_GS'] and not receipt['benchmark_heldout_used'] and not receipt['gt_camera_used']
    return dict(requests=len(expected),pseudo_targets=targets,all_ordered_windows_seeds_and_contexts_verified=True)
