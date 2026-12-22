from PIL import Image
import urllib.request,io,json,time,struct,os,hashlib
n=0
def load(u):
 for i in range(4):
  try:return urllib.request.urlopen(u,timeout=35).read()
  except Exception:
   if i==3:raise
   time.sleep(2)
with open('manifest.tsv','w') as out:
 for ds,ids in [('ScreenSpot-v2',[0,1,2,3,4,10,15,20,25,30,40,50,60,70,80,90]),('ScreenSpot-Pro',[0,6,12,18,24,40,55,65,70,80,90])]:
  rows=json.loads(load('https://datasets-server.huggingface.co/first-rows?dataset=lmms-lab/'+ds+'&config=default&split=train'))['rows']
  for j in ids:
   row=rows[j]['row']
   src=load(row['image']['src'])
   open("source%d.img"%n,"wb").write(src)
   im=Image.open(io.BytesIO(src)).convert('RGB')
   w,h=im.size;scale=min(1,(1395*1024/(w*h))**0.5)
   x,y=round(w*scale/32),round(h*scale/32)
   if x*y>1395:x=1395//y
   a=im.resize((x*32,y*32),Image.Resampling.BICUBIC).tobytes()
   with open('gui%d.rgb'%n,'wb') as f:f.write(struct.pack('<ii',x*32,y*32));f.write(a)
   print(n,ds,j,row['img_filename'],x,y,x*y,hashlib.sha256(a).hexdigest(),sep='\t',file=out,flush=True)
   n+=1
