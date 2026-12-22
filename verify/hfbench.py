from oracle import *
import time,statistics as st
from PIL import Image
from transformers.models.qwen2_vl.image_processing_qwen2_vl_fast import Qwen2VLImageProcessorFast
hf=Qwen2VLImageProcessorFast(patch_size=16,merge_size=2,temporal_patch_size=2,image_mean=[.5]*3,image_std=[.5]*3,min_pixels=4*1024,max_pixels=1395*1024)
random.seed(813)
imgs=[Image.open('source%d.img'%i).convert('RGB') for i in [0,2,19]]
def proc(img):return hf(images=[img],return_tensors='pt')
x=proc(imgs[0])
print('HF',x.pixel_values.shape,x.pixel_values.dtype,x.image_grid_thw,flush=True)
for i,img in enumerate(imgs):
    out=proc(img)
    p,g=out.pixel_values,out.image_grid_thw
    check(p,g,ts)
    for t in [0,4/255]:
        for j in range(-5,40):
            for b in random.sample([0,1,2],3):
                c=time.thread_time_ns();s=time.perf_counter_ns()
                result=proc(img)
                if b:
                    k=(orig if b==1 else new)(result.pixel_values,result.image_grid_thw,t)
                e=time.perf_counter_ns();d=time.thread_time_ns()
                if j>=0:print('RUN',i,t,b,j,(e-s)/1e6,(d-c)/1e6,flush=True)
                assert torch.equal(p,result.pixel_values)
print('HF PASS',flush=True)
