from oracle import *
import time,statistics as st,csv
random.seed(73)
def sample(i):
    if i<27:return gui(i)
    n=2**(i-27+8)
    w=16 if n==256 else 32 if n<=1024 else 64
    a=np.random.default_rng(42).integers(0,256,(32*(n//w),32*w,3),np.uint8)
    a[len(a)//2:]=117
    return a
with open('raw.csv','w') as out:
 print('image,tokens,t,method,k,trial,wall_ms,cpu_ms',file=out)
 for i in range(32):
    u,g=pack(sample(i)); p=u.float()/127.5-1; n=len(p)//4
    f=p.view(-1,3,2,256)[:,:,0].reshape(-1,768).contiguous()
    for t in [0,4/255]:
        a=orig(p,g,t)[0];k=len(a)//4
        assert torch.equal(a[::4]//4,new(p,g,t)[0])
        steps={'A':lambda:orig(p,g,t),'B':lambda:old.compute_pixel_prune_keep_indices(f,g,2,t/.5),'C':lambda:new(p,g,t),'D':lambda:new(u,g,t),'layout':lambda:p.view(-1,3,2,256)[:,:,0].reshape(-1,768).contiguous()}
        if i==0:
            for fun in steps.values():fun()
        order=list(steps)
        for trial in range(-6,40):
            random.shuffle(order)
            for name in order:
                fun=steps[name]
                c=time.thread_time_ns();s=time.perf_counter_ns()
                obj=fun()
                e=time.perf_counter_ns();d=time.thread_time_ns()
                if trial>=0: print(i,n,t,name,(len(obj[0]) if name in ('C','D') else k),trial,(e-s)/1e6,(d-c)/1e6,sep=',',file=out)
                del obj
        print(i,n,t,k,flush=True)
        out.flush()
