import sys, json, numpy as np, tifffile, glob, os
R=os.path.expanduser('~/vesuvius-3d-ink')
for seg in sys.argv[1:]:
    d=glob.glob(f'{R}/data/targets/*/{seg}')[0]; m=json.load(open(f'{d}/meta.json'))
    src=tifffile.imread(f"{R}/{m['fine_ink_map']}", maxworkers=4)
    if src.ndim==3: src=src[...,0]
    s=src[::2,::2]
    h=np.bincount(s.ravel(),minlength=256); c=np.cumsum(h)/h.sum()
    ink=s[s>=128]; hi=np.bincount(ink.ravel(),minlength=256)[128:]
    print(seg, 'shape',src.shape,'frac>=x:', {t:round(float((s>=int(t*255)).mean()),4) for t in (0.13,0.3,0.5,0.6,0.7,0.8,0.9,0.95)})
    print('  percentiles of pixels>=0.5:', {p:round(float(np.percentile(ink,p))/255,3) for p in (10,25,50,75,90)})
    print('  coarse hist (bins of 0.1):', np.round(np.add.reduceat(h,np.arange(0,256,26))/h.sum(),4).tolist())
