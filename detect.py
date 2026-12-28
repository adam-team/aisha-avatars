"""Face, gaze, hands and pose for one frame. All coordinates are source pixels."""
import cv2, numpy as np, mediapipe as mp
from mediapipe.tasks.python import vision as V, BaseOptions as B
class Detect:
    def __init__(s,cx=900):
        R=V.RunningMode.VIDEO
        s.f=V.FaceLandmarker.create_from_options(V.FaceLandmarkerOptions(base_options=B(model_asset_path="face_landmarker.task"),running_mode=R,num_faces=1,output_face_blendshapes=True,output_facial_transformation_matrixes=True))
        s.h=V.HandLandmarker.create_from_options(V.HandLandmarkerOptions(base_options=B(model_asset_path="hand_landmarker.task"),running_mode=R,num_hands=2,min_hand_detection_confidence=.35,min_tracking_confidence=.4))
        s.p=V.PoseLandmarker.create_from_options(V.PoseLandmarkerOptions(base_options=B(model_asset_path="pose_landmarker_full.task"),running_mode=R))
        s.cx=cx
    def __call__(s,rgb,ms):
        H,W=rgb.shape[:2]; x0=int(np.clip(s.cx-H/2,0,W-H)); c=np.ascontiguousarray(rgb[:,x0:x0+H]); im=mp.Image(image_format=mp.ImageFormat.SRGB,data=c); d={}
        r=s.f.detect_for_video(im,ms)
        if r.face_landmarks:
            p=np.array([[q.x*H+x0,q.y*H] for q in r.face_landmarks[0]]); d["pts"]=p; d["box"]=[*p.min(0),*p.max(0)]; s.cx+=.05*(p[:,0].mean()-s.cx)
            M=np.array(r.facial_transformation_matrixes[0])[:3,:3]; d["yaw"]=float(np.degrees(np.arctan2(M[0,2],M[2,2]))); d["pitch"]=float(np.degrees(-np.arcsin(np.clip(M[1,2]/np.linalg.norm(M[:,2]),-1,1))))
            d["lip"]=float(np.linalg.norm(p[13]-p[14])/np.linalg.norm(p[10]-p[152])); b={q.category_name:q.score for q in r.face_blendshapes[0]}
            d["ex"]=(b["eyeLookOutLeft"]+b["eyeLookInRight"]-b["eyeLookInLeft"]-b["eyeLookOutRight"])/2; d["ey"]=(b["eyeLookUpLeft"]+b["eyeLookUpRight"]-b["eyeLookDownLeft"]-b["eyeLookDownRight"])/2
            d["blink"]=(b["eyeBlinkLeft"]+b["eyeBlinkRight"])/2; d["smile"]=(b["mouthSmileLeft"]+b["mouthSmileRight"])/2; d["jaw"]=b["jawOpen"]; d["brow"]=b["browInnerUp"]
        r=s.h.detect_for_video(im,ms); d["hands"]=[[min(q.x for q in l)*H+x0,min(q.y for q in l)*H,max(q.x for q in l)*H+x0,max(q.y for q in l)*H] for l in r.hand_landmarks]
        r=s.p.detect_for_video(im,ms)
        if r.pose_landmarks:
            l=r.pose_landmarks[0]; d["sh"]=(l[11].y+l[12].y)/2*H; d["wr"]=[[l[i].x*H+x0,l[i].y*H,l[i].visibility] for i in (15,16,17,18,19,20)]
        return d
