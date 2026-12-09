import cv2
import numpy as np
from src.multiview3d.geometry import reconstruct

def test_synthetic_scene():
    rng=np.random.default_rng(7)
    X=np.c_[rng.uniform(-1,1,160),rng.uniform(-.7,.7,160),rng.uniform(3,7,160)]
    K=np.array([[680.,0,320],[0,680,240],[0,0,1]])
    R,_=cv2.Rodrigues(np.array([.015,-.07,.01]))
    t=np.array([.55,.02,.03])
    def project(x):
        h=(K@x.T).T
        return h[:,:2]/h[:,2,None]
    result=reconstruct(project(X),project((R@X.T).T+t),K,threshold_px=.5)
    assert result.inliers>=130
    assert result.median_reprojection_px<.05
    assert np.dot(result.t.ravel(),t)/np.linalg.norm(t)>.9
