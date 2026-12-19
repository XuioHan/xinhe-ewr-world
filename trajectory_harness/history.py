"""Independent feature selection near the modeled palm. No future clip is needed."""
import numpy as np
from .tracking import grayscale, match


def palm_tracks(frames, center):
    gray = grayscale(frames)
    h,w = gray.shape[1:]
    candidates = []
    for dx in (-12,-6,0,6,12):
        for dy in (-12,-6,0,6,12):
            x,y = np.rint(center).astype(int)+[dx,dy]
            if 5<=x<w-5 and 5<=y<h-5 and gray[0,y-4:y+5,x-4:x+5].std()>=8:
                candidates.append([x,y])
    seeds = np.asarray(candidates,dtype=float).reshape(-1,2)
    tracks = np.full((len(gray),len(seeds),2),np.nan)
    tracks[0] = seeds
    support = []
    for t in range(1,len(gray)):
        for j in np.flatnonzero(np.isfinite(tracks[t-1,:,0])):
            point = tracks[t-1,j]
            opts = dict(radius=30,min_score=.82,min_margin=.06)
            nxt = match(gray[t-1],gray[t],point,**opts)
            if nxt is None:
                continue
            rev = match(gray[t],gray[t-1],nxt,**opts)
            if rev is not None and np.linalg.norm(rev-point)<=1.5:
                tracks[t,j] = nxt
        # Reject mutually inconsistent displacements rather than fitting a single surviving patch.
        valid = np.flatnonzero(np.isfinite(tracks[t,:,0]))
        if len(valid):
            moves = tracks[t,valid]-tracks[t-1,valid]
            agree = np.linalg.norm(moves[:,None]-moves[None,:],axis=2)<=4
            best = agree[np.argmax(agree.sum(axis=1))]
            if best.sum()<2 or best.sum()*2<=len(valid):
                best[:] = False
            tracks[t,valid[~best]] = np.nan
        support.append(int(np.isfinite(tracks[t,:,0]).sum()))
    return seeds,tracks[1:],support
