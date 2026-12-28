"""Checks on the finished file itself."""
import json, os, subprocess, sys, numpy as np, cv2
n=sys.argv[1]; f=f"o/{n}.mp4"; J=json.load(open(f"o/{n}.json")); R=J["frames"]; N=len(R); sh=lambda *a: subprocess.run(a,capture_output=True,text=True)
print(sh("ffprobe","-v","error","-count_packets","-show_entries","stream=codec_name,width,height,r_frame_rate,nb_read_packets,duration,bit_rate,sample_rate,channels:format=duration,size,bit_rate","-of","compact",f).stdout)
print(*[l for l in sh("ffmpeg","-hide_banner","-nostats","-i",f,"-af","ebur128=peak=true:framelog=quiet","-vf","scale=270:-2,freezedetect=n=0.0003:d=1,blackdetect=d=0.1,select='gt(scene,0.12)',showinfo","-f","null","-").stderr.splitlines() if any(k in l for k in ("I: ","Peak:","freeze_start","black_start","pts_time"))],sep="\n")
d=np.array(J["diff"][1:]); print("frame change: median",round(float(np.median(d)),2),"max",d.max(),"at s",int(d.argmax())/25)
box=np.array([r.get("box",[np.nan]*4) for r in R],float); H=np.nanmedian(box[:,3]-box[:,1]); chin=np.nanmedian(box[:,3]); top=np.array([min([h[1] for h in r["hands"]]+[1080]) for r in R]); wr=np.array([min([w[1] for w in r["wr"] if w[2]>.5]+[1080]) for r in R]); rel=(np.minimum(top,wr)-chin)/H
print("face box x",np.nanmin(box[:,0]),np.nanmax(box[:,2]),"y",np.nanmin(box[:,1]),np.nanmax(box[:,3]),"| crop x",J["cfg"]["cx"]-304,J["cfg"]["cx"]+304)
print("hand top below chin, in face heights: min",round(float(rel.min()),2),"p1",round(float(np.percentile(rel,1)),2),"at s",int(rel.argmin())/25)
g=lambda k: np.array([r.get(k,np.nan) for r in R],float); print("yaw p5/50/95",np.nanpercentile(g("yaw"),[5,50,95]).round(1),"eye x",np.nanpercentile(g("ex"),[5,50,95]).round(2))
# sound of the finished file against the camera's own sound: must be within one frame everywhere
rd=lambda p: np.frombuffer(subprocess.run(["ffmpeg","-v","error","-i",p,"-map","0:a","-f","f32le","-ac","1","-ar","16000","-"],capture_output=True).stdout,np.float32)
A,C=rd(f),rd("cam.wav"); lg=[]
for s in np.linspace(0,max(min(len(A),len(C))/16000-15,0),7):
    a,b=A[int(s*16000):int((s+15)*16000)],C[int(s*16000):int((s+15)*16000)]; m=min(len(a),len(b)); n2=1<<int(np.ceil(np.log2(2*m))); X=np.fft.rfft(a[:m],n2)*np.conj(np.fft.rfft(b[:m],n2)); fr=np.fft.rfftfreq(n2,1/16000); cc=np.abs(np.fft.irfft(X/(np.abs(X)+1e-9)*((fr>150)&(fr<3500)),n2)); q=int(cc.argmax()); q=q-n2 if q>n2//2 else q; lg.append(round(q/16,1))
print("SOUND finished file minus camera, ms:",lg)
lip=np.nan_to_num(g("lip")); mv=np.abs(np.gradient(lip)); e=np.array(J["env"]); e=np.log(np.sqrt((e[:2*(len(e)//2)].reshape(-1,2)**2).mean(1))+.003); m=min(N,len(e)); bp=lambda x: np.convolve(x,[.25,.5,.25],"same")-np.convolve(x,np.ones(25)/25,"same"); a,b=bp(mv[:m]),bp(e[:m]); L=np.arange(-25,26); co=np.array([np.corrcoef(a[25+l:m-25+l],b[25:m-25])[0,1] for l in L]); print("LIPS movement leads voice by",int(-L[co.argmax()]*40),"ms, corr",round(float(co.max()),2))
# flicker: brightness of the cheeks, second difference frame to frame, and contact sheets (one frame a second)
p=subprocess.Popen(["ffmpeg","-v","error","-i",f,"-vf","scale=540:960","-f","rawvideo","-pix_fmt","rgb24","-"],stdout=subprocess.PIPE); T=[]; sk=[]; q=0; x0=J["cfg"]["cx"]-303.75
for j in range(N):
    im=np.frombuffer(p.stdout.read(540*960*3),np.uint8).reshape(960,540,3)
    if not np.isnan(box[j,0]):
        x=((box[j,[0,2]]-x0)*.8889).astype(int); y=(box[j,[1,3]]*.8889).astype(int); w=x[1]-x[0]; h=y[1]-y[0]; c=im[y[0]+h*45//100:y[0]+h*65//100,max(x[0]+w//5,0):x[0]+4*w//5]; sk.append(c.mean() if c.size else np.nan)
    if j%25==0: t=cv2.resize(im,(216,384),interpolation=cv2.INTER_AREA).copy(); cv2.putText(t,str(j//25),(6,24),0,.7,(255,255,0),2); T.append(t)
    if j in (N//5,N//2,4*N//5):
        full=sh; subprocess.run(["ffmpeg","-v","error","-y","-ss",str(j/25),"-i",f,"-frames:v","1","-q:v","2",f"o/{n}_full_{j//25}.jpg"])
sk=np.array(sk); rw=np.array([r["raw"] for r in R if r.get("raw") is not None]); print("source for comparison: median",round(float(np.median(np.abs(np.diff(rw,2)))),3),"p99",round(float(np.percentile(np.abs(np.diff(rw,2)),99)),3)); print("FLICKER skin 2nd diff: median",round(float(np.nanmedian(np.abs(np.diff(sk,2)))),3),"p99",round(float(np.nanpercentile(np.abs(np.diff(sk,2)),99)),3))
while len(T)%12: T.append(T[0]*0)
for i in range(0,len(T),48): cv2.imwrite(f"o/{n}_sheet{i//48}.jpg",cv2.cvtColor(np.vstack([np.hstack(T[k:k+12]) for k in range(i,min(i+48,len(T)),12)]),cv2.COLOR_RGB2BGR),[1,86])
print("sha256",sh("sha256sum",f).stdout)
