"""Tree4 adaptation of SACA, Eqs. 12-16 and Appendix B.2. No additional heads."""
import torch
import torch.nn.functional as F
from saca_rules import PAPER

def policy(hc,hu,ac,w,joint):
    grid=((hc[0].float()+(w-1.)*(hc[0].float()-hu[0].float()))/.25).log_softmax(-1)
    cmd=(joint(ac[0])/.25).log_softmax(-1)
    return grid,cmd

def divergence(current,reference):
    """Exact KL of the factored policy over all 512 x 121 legal pairs, for the same CFG w."""
    p,a=current
    r,b=reference
    return (p.exp()*((p-r)+(a.exp()*(a-b)).sum(-1))).sum().clamp_min(0)

def objective(record, current, reference):
    grid,cmd=current
    q,j=record['query'],record['action']
    lp=grid[q]+cmd[q,j]
    ratio=(lp-record['logp']).exp()
    zero=lp*0.
    grpo=align=correct=repair=kl=zero
    if record['adv']!=0.:
        kl=divergence(current,reference).detach()
        adv=record['adv']-PAPER['beta']*kl
        grpo=-torch.minimum(ratio*adv,ratio.clamp(.8,1.2)*adv)
    if record['align']:
        align=-lp
    if record['repair']:
        if record['adv'] or record['align'] or record['positive']:
            raise ValueError('repaired suffix must be imitation only')
        repair=-lp
    if record['positive']:
        if record['align'] or any(a==j for _,a in record['positive']):
            raise ValueError('invalid contrastive target')
        # Use the probability mass of the verified set. Contrast ONLY against the sampled pair.
        positives=torch.stack([grid[g]+cmd[g,a] for g,a in record['positive']])
        correct=F.softplus(lp-torch.logsumexp(positives,dim=0))
    total=grpo+PAPER['align']*align+PAPER['correct']*correct+PAPER['repair']*repair
    return torch.stack([total,ratio,grpo,align,correct,repair,kl])

def sample(net,ref,record,data,joint):
    def predict(model):
        hc,ac=model.run(data['c'],data['z'])
        hu,_=model.run(data['u'],data['z'])
        return policy(hc,hu,ac,record['w'],joint)
    # Reference evaluation occurs in both the no-grad and recomputation pass.
    with torch.no_grad():
        frozen=predict(ref) if record['adv'] else None
    return objective(record,predict(net),frozen)
