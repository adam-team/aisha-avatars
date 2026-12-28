"""One avatar: a single unbroken take from one camera. Matte skin, colour, still 9:16 frame, clean microphone voice."""
import json, os, re, subprocess, sys, time, threading, queue, numpy as np, cv2
from concurrent.futures import ThreadPoolExecutor
import face_retouch as FR
from detect import Detect
from lib import *
cfg=next(c for c in json.load(open("takes.json")) if c["id"]==sys.argv[1]); N0=int(sys.argv[2]) if len(sys.argv)>2 else 0      # optional short trial
FPS=25; F0=round(cfg["start"]*FPS); N=N0 or round((cfg["end"]-cfg["start"])*FPS); W,H=1920,1080; OW,OH=1080,1920; S=OH/H; SZ=W*H*3; cv2.setNumThreads(1); os.makedirs("o",exist_ok=True)
name=cfg["id"]; CAMP=CAM[cfg["cam"]]; x0=cfg["cx"]-OW/S/2
def source(a,n):
    """n frames from frame a; if the link drops, reopen exactly where it stopped"""
    got=0; tries=0; p=None
    while got<n:
        if p is None: p=subprocess.Popen(["ffmpeg","-v","error",*NET,"-ss",f"{max((a+got)/FPS-.02,0):.3f}","-i",href(CAMP),"-an","-frames:v",str(n-got),"-vf","scale=in_color_matrix=bt709:in_range=auto","-f","rawvideo","-pix_fmt","rgb24","-"],stdout=subprocess.PIPE,bufsize=SZ*2)
        b=p.stdout.read(SZ)
        if len(b)<SZ:
            p.kill(); p=None; tries+=1; assert tries<8,"source broke"; print("reopen at",got,flush=True); time.sleep(4); continue
        got+=1; yield np.frombuffer(b,np.uint8).reshape(H,W,3)
    p.stdout.close(); p.wait()
def voice():
    SR=48000; f=lambda *a,**k: subprocess.run(["ffmpeg","-v","error","-y",*a],check=True,capture_output=True,**k)
    t0=F0/FPS; d=N/FPS; m0=t0+cfg["offset"]-12; pre=max(0,-m0); m0=max(m0,0)
    f(*NET,"-ss",f"{m0:.4f}","-t",f"{d+24:.3f}","-i",href(MIC[cfg["mic"]]),"-af","adeclip,highpass=f=70","-ac","1","-ar",str(SR),"-c:a","pcm_s16le","mic.wav")
    f(*NET,"-ss",f"{t0:.4f}","-t",f"{d:.3f}","-i",href(CAMP),"-vn","-ac","1","-ar",str(SR),"cam.wav")
    rd=lambda p: np.frombuffer(f("-i",p,"-f","f32le","-ac","1","-ar",str(SR),"-").stdout,np.float32).copy()
    m,c=rd("mic.wav"),rd("cam.wav"); lag=[]
    for q in np.linspace(0,max(d-20,0),5):                                    # exact offset, measured on this very take
        i=int(q*SR); r=c[i:i+20*SR]; lo=max(i,0); h=m[lo:lo+44*SR]; n=1<<int(np.ceil(np.log2(len(r)+len(h))))
        X=np.fft.rfft(h,n)*np.conj(np.fft.rfft(r,n)); fr=np.fft.rfftfreq(n,1/SR); X=X/(np.abs(X)+1e-9)*((fr>150)&(fr<3500)); cc=np.abs(np.fft.irfft(X,n)[:max(len(h)-len(r)+1,1)]); k=int(cc.argmax()); pk=cc[k]; cc[max(0,k-2400):k+2400]=0; lag.append((k/SR,float(pk/cc.max())))
    print("SYNC start in mic file",[f"{a:.4f}/{b:.1f}" for a,b in lag],flush=True); good=[a for a,b in lag if b>1.5]; off=float(np.median(good)); assert len(good)>=2 and max(abs(a-off) for a in good)<.03,lag
    subprocess.run(["./df","--atten-lim-db","24","--compensate-delay","-o","dn","mic.wav"],check=True,capture_output=True)
    dn,raw=rd("dn/mic.wav"),rd("mic.wav"); n=min(len(dn),len(raw)); x=dn[:n]*.95+raw[:n]*.05; x.tofile("x.f32")
    chain="highpass=f=75,equalizer=f=230:t=q:w=1.0:g=-3.5,equalizer=f=420:t=q:w=1.1:g=-2.5,equalizer=f=2700:t=q:w=0.8:g=3.5,treble=g=-1.5:f=7500,deesser=i=0.45:m=0.5:f=0.5,"
    I=["-f","f32le","-ar",str(SR),"-ac","1"]; lufs=lambda af: float(re.findall(r"I:\s+(-?[\d.]+) LUFS",subprocess.run(["ffmpeg","-hide_banner","-nostats",*I,"-i","x.f32","-af",af+"ebur128","-f","null","-"],capture_output=True,text=True).stderr)[-1])
    g=-22-lufs(chain); chain+=f"volume={g:.2f}dB,acompressor=threshold=-24dB:ratio=2.2:attack=12:release=160:knee=6,"; g2=-16-lufs(chain); chain+=f"volume={g2:.2f}dB,alimiter=limit=0.8:level=false,"
    f(*I,"-i","x.f32","-af",chain+f"atrim=start={off:.5f}:duration={d:.3f},asetpts=PTS-STARTPTS,afade=t=in:d=0.02,afade=t=out:st={d-.03:.3f}:d=0.03,apad=whole_dur={d:.3f}","-ar",str(SR),"voice.wav")
    e=rd("voice.wav"); r=np.sqrt((e[:len(e)//960*960].reshape(-1,960)**2).mean(1)+1e-12); print("NOISE floor dB below speech",round(float(20*np.log10(np.percentile(r,90)/np.percentile(r,5))),1),flush=True); return r
def finish(img,p,k,tone):
    if p is not None: img=FR.retouch(img,p.astype(np.float32),shine=cfg["shine"],lines=cfg["lines"],k=k,tone=[tone])
    M=np.float32([[S,0,(-x0+.5)*S-.5],[0,S,.5*S-.5]])                          # the same matrix for every frame: the picture never moves
    a=cv2.warpAffine(img.astype(np.float32)/255,M,(OW,OH),flags=cv2.INTER_LANCZOS4,borderMode=cv2.BORDER_REPLICATE)
    a=a*1.3-cv2.GaussianBlur(a,(0,0),2.0)*.3; return (np.clip(a,0,1)*65535+.5).astype(np.uint16).tobytes()
vt=ThreadPoolExecutor(1).submit(voice)
vf=f"[0:v]format=gbrp12le,lut3d=looks/{cfg['look']}.cube,split[a][b];[b]scale=270:-2,gblur=sigma=9,scale={OW}:{OH}:flags=bilinear[g];[a][g]blend=all_mode=screen:all_opacity={cfg['glow']},vignette=PI/6.5,scale=out_color_matrix=bt709:out_range=tv:sws_dither=ed,format=yuv420p[v]"
enc=subprocess.Popen(["ffmpeg","-v","error","-y","-f","rawvideo","-pix_fmt","rgb48le","-s",f"{OW}x{OH}","-r","25","-i","-","-filter_complex",vf,"-map","[v]","-c:v","libx264","-preset","medium","-crf","13","-maxrate","45M","-bufsize","60M","-profile:v","high","-g","50","-colorspace","bt709","-color_primaries","bt709","-color_trc","bt709","v.mp4"],stdin=subprocess.PIPE)
pool=ThreadPoolExecutor(4); D=Detect(cfg["cx"]); Q=[]; log=[]; last=None; miss=0; k=tone=None; t0=time.time(); prev=None; cutmax=[]
for j,img in enumerate(source(F0,N)):
    d=D(img,j*40); p=d.get("pts"); s=cv2.resize(img,(192,108),interpolation=cv2.INTER_AREA).astype(np.float32)
    cutmax.append(0 if prev is None else float(np.abs(s-prev).mean())); prev=s
    if p is None: miss+=1; p=last if miss<=6 else None
    else:
        miss=0
        if last is not None: mv=np.median(p-last,0); p=last+mv+(p-last-mv)*.6                # follow the head at once, calm the jitter of the points
        last=p; w=np.ptp(p[:,0])/480; k=w if k is None else k+.05*(w-k)
        t=[]; FR.retouch(img,p.astype(np.float32),k=k,tone=t) if (tone is None or j%25==0) else None
        if t: tone=t[0] if tone is None else tone*.9+t[0]*.1
    r={"j":j}
    if "box" in d:
        X0,Y0,X1,Y1=map(int,d["box"]); fw,fh=X1-X0,Y1-Y0; q=img[Y0+fh*45//100:Y0+fh*65//100,max(X0+fw//5,0):X0+4*fw//5]; r["raw"]=round(float(q.mean()),3) if q.size else None
    for q in ("yaw","pitch","ex","ey","blink","smile","jaw","lip","sh"):
        if q in d: r[q]=round(d[q],4)
    if "box" in d: r["box"]=[round(float(v)) for v in d["box"]]
    r["hands"]=[[round(v) for v in h] for h in d["hands"]]; r["wr"]=[[round(v[0]),round(v[1]),round(v[2],2)] for v in d.get("wr",[])]; log.append(r)
    Q.append(pool.submit(finish,img,p,k,tone))
    while len(Q)>6: enc.stdin.write(Q.pop(0).result())
    if j%500==0: print(j,N,f"{(j+1)/(time.time()-t0):.1f} fps",flush=True)
for q in Q: enc.stdin.write(q.result())
enc.stdin.close(); assert enc.wait()==0; env=vt.result()
out=f"o/{name}.mp4"
subprocess.run(["ffmpeg","-v","error","-y","-i","v.mp4","-i","voice.wav","-map","0:v","-map","1:a","-c:v","copy","-af","aformat=channel_layouts=stereo","-c:a","aac","-b:a","320k","-movflags","+faststart",out],check=True)
json.dump(dict(cfg=cfg,frames=log,diff=[round(v,2) for v in cutmax],env=[round(float(v),5) for v in env]),open(f"o/{name}.json","w"))
print("DONE",name,"frames",len(log),"no face",sum("box" not in r for r in log),os.path.getsize(out)/1e6,"MB")
