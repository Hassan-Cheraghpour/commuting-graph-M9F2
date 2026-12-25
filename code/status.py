import json,glob
t=sum(json.load(open(f))['tested'] for f in glob.glob('ckpt_*.json'))
b=sum(len(json.load(open(f))['bad']) for f in glob.glob('ckpt_*.json'))
print(f'tested {t:,} of about 40,500,000 ({100*t/4.05e7:.1f}%), no-pair candidates {b}')
