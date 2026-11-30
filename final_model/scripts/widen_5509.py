exec(open('diag_5509.py').read().split('print("range_method')[0])
W0=1.4
tg = f.day.astype(str).isin(["2026-11-26", "2026-11-27"]); g=f[~tg].copy()
for w in [0.9,1.0,1.1,1.2,1.3,1.4,1.5]:
    m=g.predicted_load_mw; lo=m-(m-g.predicted_low_mw)*w/W0; hi=m+(g.predicted_high_mw-m)*w/W0; a=g.act
    c=(0.5*(a-m).abs()+0.1*(hi-lo)+(lo-a).clip(lower=0)+(a-hi).clip(lower=0))/1.5
    blk=g.block
    print(f"widen {w}: CRPS {c.mean():.1f} inside {((a>=lo)&(a<=hi)).mean()*100:.0f}% width {(hi-lo).mean():.0f} | by block", c.groupby(blk,observed=True).mean().round(1).tolist())
print('days used:', sorted(g.day.astype(str).unique()), 'n', len(g))
