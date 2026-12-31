"""Immutable input order, durable per-slot replacements only for confirmed black images."""
from common import *
import fcntl
def choose(n,failed=None):
    path=work/'slots.json'
    with (root/f'slots-{rd}.lock').open('a') as lk:
        fcntl.flock(lk,fcntl.LOCK_EX)
        x=read(path) if path.exists() else dict(order=[],excluded=[],next=[0,1],history=[])
        order=x['order']
        def allocate(i):
            p=i%2
            k=x['next'][p]
            if k>=1940:raise RuntimeError('verified route pool exhausted')
            x['next'][p]+=2
            return k
        change=False
        while len(order)<n:
            order.append(allocate(len(order)))
            change=True
        if failed is not None:
            i,old,why=failed
            assert old==order[i] and not (work/'groups'/('%03d'%i)/'COMPLETE.json').exists()
            k=allocate(i)
            x['excluded'].append(old)
            order[i]=k
            x['history'].append(dict(slot=i,old=old,replacement=k,reason=why,stamp=now()))
            change=True
        assert len(order)==len(set(order)) and all(i%2==k%2 for i,k in enumerate(order))
        assert not set(order).intersection(x['excluded'])
        if change:store(path,x)
        return order[:n]
