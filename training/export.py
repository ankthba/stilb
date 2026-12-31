import sys,numpy as np,torch
c=torch.load(sys.argv[1],map_location='cpu',weights_only=True); s=c['sd']; f=open(sys.argv[2],'wb'); np.array([179,14,c['h1'],c['h2'],4],'<u4').tofile(f)
for k,t in (('w1',0),('b1',0),('sk',0),('l2.weight',1),('l2.bias',0),('l3.weight',1),('l3.bias',0),('o.weight',1),('o.bias',0)): a=s[k].float(); (a.T if t else a).contiguous().numpy().astype('<f4').tofile(f)
print('bytes',f.tell())
