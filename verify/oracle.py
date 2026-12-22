import torch,numpy as np,random,sys,importlib.util,os
from pathlib import Path
torch.set_num_threads(1)
torch.ops.load_library('./ops.so')
import old
spec=importlib.util.spec_from_file_location("pp","../vllm/multimodal/pixelprune.py")
pp=importlib.util.module_from_spec(spec);spec.loader.exec_module(pp)
def orig(p,g,t):
    a=p.view(-1,3,2,16,16)[:,:,0].reshape(-1,768).contiguous()
    return old.compute_pixel_prune_keep_indices(a,g,2,t/0.5)
def new(p,g,t):
    return pp.select_merged_indices(p,g,2,2,t,[.5]*3,[.5]*3)
def pack(a):
    h,w=a.shape[:2]
    a=torch.from_numpy(a.copy()).view(h//32,2,16,w//32,2,16,3).permute(0,3,1,4,6,2,5).reshape(-1,3,1,256)
    return a.expand(-1,-1,2,-1).reshape(-1,1536),torch.tensor([[1,h//16,w//16]])
def gui(i):
    with open(f'gui{i}.rgb','rb') as f:
        w,h=np.fromfile(f,dtype=np.int32,count=2)
        return np.fromfile(f,np.uint8).reshape(h,w,3)
def check(p,g,ts):
    for t in ts:
        k=new(p,g,t)
        q=orig(p,g,t)
        for a,b in zip(k,q,strict=True):
            assert torch.equal((a[:,None]*4+torch.arange(4)).flatten(),b),(g,t,a,b)
ts=[0,2/255,4/255,8/255,16/255,.05,.1]
if __name__=='__main__':
    torch.manual_seed(402)
    rng=random.Random(921)
    print('torch',torch.__version__,torch.compiled_with_cxx11_abi(),flush=True)
    print('abi',new(torch.zeros(20,1536),torch.tensor([[1,2,10]]),.01),flush=True)
    for j in range(1000):
        h,w=rng.randint(1,6),rng.randint(1,7)
        a=torch.randint(0,30,(h*w,1)).float().expand(-1,4*1536).reshape(-1,1536).contiguous()
        if j%4==1:a[:,-257]=torch.randint(0,5,(len(a),)).float()
        if j%4==2:a.uniform_()
        if j%4==3:a[:len(a)//2]=0
        p=a/127.5-1
        if j%9==0:p=p.repeat_interleave(2,dim=1)[:,::2]
        check(p,torch.tensor([[1,2*h,2*w]]),ts)
        if j%100==0:print(j,flush=True)
    print("random 7000 PASS",flush=True)
    for i in range(27):
        p,g=pack(gui(i))
        check(p.float()/127.5-1,g,ts)
        print("gui",i,flush=True)
    print("GUI 189 PASS",flush=True)
