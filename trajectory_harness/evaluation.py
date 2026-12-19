"""Post-prediction evaluation in the real camera's pixel coordinates."""
import numpy as np
from PIL import Image, ImageDraw
from tempfile import TemporaryDirectory
from pathlib import Path
from .media import mp4_writer, timestamps
from .tracking import cotracker_reference, grayscale, read_clip, track


def reference(obs, suffix, first_t, horizon, checkpoint=None):
    h, w = obs.frames.shape[1:3]
    frames, ts = read_clip(suffix, w, h)
    times = ts + first_t
    keep = times <= horizon + 1e-6
    if first_t <= 0 or not keep.any():
        raise ValueError("No future reference frames inside forecast horizon.")
    video = np.concatenate([obs.frames[-1:], frames[keep]])
    xy = (cotracker_reference(video, obs.xy[-1], checkpoint) if checkpoint else
          track(grayscale(video), obs.xy[-1]))
    return times[keep], xy[1:], video[1:]


def metrics(pred, truth, anchors, width, height):
    visible = np.isfinite(truth).all(axis=-1)
    delta = (pred-truth) * [256/width, 256/height]
    error = np.linalg.norm(delta, axis=-1)
    displacement = np.linalg.norm((truth-anchors)*[256/width,256/height], axis=-1)
    pred_disp = (pred-anchors)*[256/width,256/height]
    pred_length = np.linalg.norm(pred_disp,axis=-1)
    dot = np.sum(pred_disp * ((truth-anchors)*[256/width,256/height]),axis=-1)
    moving = visible & (displacement >= 4)
    direction_mask = moving & (pred_length >= 1)
    def mean(values, mask):
        return float(values[mask].mean()) if mask.any() else None
    thresholds = {str(i):mean(error<i, visible) for i in (1,2,4,8,16)}
    return dict(ade_256px=mean(error,visible), fde_256px=mean(error[-1],visible[-1]),
                moving_ade_256px=mean(error,moving), pts_within=thresholds,
                visible=int(visible.sum()), total=visible.size, moving=int(moving.sum()),
                direction_cosine=mean(dot/np.maximum(pred_length*displacement,1e-9),direction_mask),
                direction_count=int(direction_mask.sum()),
                displacement_bias_256px=mean(pred_length-displacement,visible),
                coverage=float(visible.mean()), final_visible=int(visible[-1].sum()),
                visible_per_query=visible.sum(axis=0).tolist(),
                visible_per_frame=visible.sum(axis=1).tolist(),
                final_moving=int(moving[-1].sum()),
                moving_fde_256px=mean(error[-1], moving[-1]),
                stationary_baseline_moving_ade_256px=mean(displacement, moving))


def track_video(run, frames, ts, truth, predicted, speed):
    """Overlay projected EWR queries and accepted image tracks at the real frame times."""
    out = run/"tracks.mp4"
    h, w = frames.shape[1:3]
    n = max(1,round(ts[-1]*24/speed))
    times = np.linspace(0,ts[-1],n+1)[1:]
    indices = np.searchsorted((ts[1:]+ts[:-1])/2,times[times >= ts[0]-1e-6])
    with TemporaryDirectory(dir=run) as tmp:
        staged = Path(tmp)/out.name
        with mp4_writer(staged,w,h+20,n*speed/ts[-1]) as stream:
            for idx in indices:
                img = Image.new("RGB",(w,h+20))
                img.paste(Image.fromarray(frames[idx]),(0,20))
                draw = ImageDraw.Draw(img)
                draw.text((2,2),"Red: EWR   Green: tracked",fill="white")
                for p,q in zip(predicted[idx],truth[idx]):
                    if np.isfinite(q).all():
                        x,y=q+[0,20]
                        draw.ellipse((x-3,y-3,x+3,y+3),outline="lime",width=2)
                    x,y=p+[0,20]
                    if -4<=x<=w+4 and 16<=y<=h+24:
                        draw.line((x-2,y,x+2,y),fill="red",width=2)
                        draw.line((x,y-2,x,y+2),fill="red",width=2)
                stream.write(img.tobytes())
        if len(timestamps(staged)) != len(indices):
            raise ValueError("Incomplete point-track overlay.")
        staged.replace(out)
