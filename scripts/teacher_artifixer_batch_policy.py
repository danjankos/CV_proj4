"""Fixed local temporal windows for ArtiFixer's one/three-target interface."""
import hashlib


def seed_for(*key):return int.from_bytes(hashlib.sha256(repr(key).encode()).digest()[:4],'little')%2147483647


def batches(items,seed,round_id,a,b):
    assert len(items) in [1,3,7,15,31,63]
    assert [spec[2] for spec,_ in items]==sorted(spec[2] for spec,_ in items)
    for start in range(0,len(items),3):
        group=items[start:start+3];assert len(group) in [1,3]
        # Preserve the qualified R1/R2 noise exactly; larger rounds use a
        # deterministic seed per local window, never a per-scene score choice.
        key=(seed,round_id,a,b,'artifixer_notext')
        if len(items)>3:key+=('local3_v1',tuple(spec[2] for spec,_ in group))
        yield group,seed_for(*key)


def bounded_source(source):
    start="        for (a,b),items in groups.items():\n"
    end="        self.residency('cpu')\n"
    assert source.count(start)==source.count(end)==1
    before=source[source.index(start):source.index(end)]
    prefix="            items.sort(key=lambda x:x[0][2]);renders="
    assert before.count(prefix)==1
    body=before.split('\n',1)[1].replace(prefix,'            renders=',1)
    old="seed=seed_for(self.args.seed,r,a,b,'artifixer_notext')"
    assert body.count(old)==1;body=body.replace(old,'seed=noise_seed')
    body=''.join('    '+line if line.strip() else line for line in body.splitlines(keepends=True))
    after="        from teacher_artifixer_batch_policy import batches\n        for (a,b),gap_items in groups.items():\n            gap_items.sort(key=lambda x:x[0][2])\n            for items,noise_seed in batches(gap_items,self.args.seed,r,a,b):\n"+body
    return source.replace(before,after)
