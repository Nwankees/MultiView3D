"""Calibrated two-view structure from motion; translation scale is unknown."""
from dataclasses import dataclass
import cv2
import numpy as np

@dataclass
class Reconstruction:
    points: np.ndarray
    R: np.ndarray
    t: np.ndarray
    matches: int
    inliers: int
    median_reprojection_px: float

def reconstruct(pixels0, pixels1, K, threshold_px=1.5):
    a, b, K = map(lambda x: np.asarray(x, dtype=np.float64), (pixels0,pixels1,K))
    if a.shape != b.shape or a.ndim != 2 or a.shape[1] != 2 or len(a) < 8:
        raise ValueError("At least 8 paired pixel coordinates required")
    if K.shape != (3,3):
        raise ValueError("K must be 3x3")
    E, mask = cv2.findEssentialMat(a,b,K,method=cv2.RANSAC,prob=.999,threshold=threshold_px)
    if E is None:
        raise ValueError("Essential matrix estimation failed")
    _, R, t, mask = cv2.recoverPose(E,a,b,K,mask=mask)
    use = mask.ravel() > 0
    a, b = a[use], b[use]
    if len(a) < 8:
        raise ValueError("Too few pose inliers")
    P0 = K @ np.column_stack((np.eye(3),np.zeros(3)))
    P1 = K @ np.column_stack((R,t))
    h = cv2.triangulatePoints(P0,P1,a.T,b.T)
    valid = np.abs(h[3]) > 1e-10
    X = np.zeros((h.shape[1],3))
    X[valid] = (h[:3,valid]/h[3,valid]).T
    valid &= np.isfinite(X).all(axis=1) & (X[:,2]>0) & (((R@X.T)+t)[2]>0)
    X,a,b = X[valid], a[valid], b[valid]
    if len(X)<8:
        raise ValueError("Too few positive-depth points")
    def reprojection(P):
        p = (P @ np.column_stack((X,np.ones(len(X)))).T).T
        return p[:,:2]/p[:,2,None]
    err = np.r_[np.linalg.norm(reprojection(P0)-a,axis=1),np.linalg.norm(reprojection(P1)-b,axis=1)]
    return Reconstruction(X,R,t,len(pixels0),len(X),float(np.median(err)))

def match_orb(im0, im1):
    if im0 is None or im1 is None:
        raise ValueError("Input images could not be loaded")
    orb = cv2.ORB_create(3500)
    gray = lambda x: cv2.cvtColor(x,cv2.COLOR_BGR2GRAY) if x.ndim==3 else x
    k0,d0 = orb.detectAndCompute(gray(im0),None)
    k1,d1 = orb.detectAndCompute(gray(im1),None)
    if d0 is None or d1 is None:
        raise ValueError("Not enough image texture")
    pairs = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(d0,d1,k=2)
    good = [m for pair in pairs if len(pair)==2 for m,n in [pair] if m.distance < .75*n.distance]
    if len(good)<8:
        raise ValueError("Not enough descriptor matches")
    return np.float64([k0[m.queryIdx].pt for m in good]),np.float64([k1[m.trainIdx].pt for m in good])

def save_ply(path, points):
    with open(path,"w",encoding="utf-8") as fp:
        fp.write(f"ply\nformat ascii 1.0\nelement vertex {len(points)}\nproperty float x\nproperty float y\nproperty float z\nend_header\n")
        for pt in points:
            fp.write(f"{pt[0]} {pt[1]} {pt[2]}\n")
