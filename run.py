"""Example: python run.py a.jpg b.jpg --fx 700 --fy 700 --cx 320 --cy 240"""
import argparse
import cv2
import numpy as np
from src.multiview3d.geometry import match_orb,reconstruct,save_ply
p=argparse.ArgumentParser()
p.add_argument("first");p.add_argument("second")
for v in ("fx","fy","cx","cy"):p.add_argument("--"+v,type=float,required=True)
p.add_argument("--output",default="cloud.ply")
a=p.parse_args()
im0=cv2.imread(a.first);im1=cv2.imread(a.second)
x,y=match_orb(im0,im1)
K=np.array([[a.fx,0,a.cx],[0,a.fy,a.cy],[0,0,1]],dtype=float)
r=reconstruct(x,y,K)
save_ply(a.output,r.points)
print(f"{r.inliers}/{r.matches} inliers; median reprojection {r.median_reprojection_px:.3f}px; saved {a.output}")
print("Monocular translation scale is unknown; positions are not metric.")
