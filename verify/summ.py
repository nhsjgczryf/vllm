from collections import defaultdict
import csv,statistics as st,math
data=defaultdict(dict)
for r in csv.DictReader(open('raw.csv')):
 g=(int(r['image']),float(r['t']),r['method'])
 data[g][r['trial']]=(float(r['wall_ms']),float(r['cpu_ms']),int(r['tokens']),int(r['k']))
def stats(x):
 a=sorted(x)
 return [round(y,4) for y in (st.median(a),a[math.ceil(.95*len(a))-1],a[0],a[-1])]
def printstats(img,t):
 totals=[]
 for m in ['A','B','C','D','layout']:
  x=[v for j in img for v in data[j,t,m].values()]
  if len(x)!=40*len(img):continue
  print(img[0],len(img),round(t,5),m,stats([r[0] for r in x]),stats([r[1] for r in x]),round(100*sum(r[3] for r in x)/sum(r[2] for r in x),3))
 for m in ['C','D']:
  ratios=[data[j,t,'A'][i][0]/v[0] for j in img for i,v in data[j,t,m].items()]
  if ratios:print('paired',m,stats(ratios))
for group in [list(range(27))]+[[i] for i in range(32)]:
 for t in [0.,4/255]:printstats(group,t)
