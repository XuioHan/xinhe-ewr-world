"""Prefix-only cut evidence, independent of the scoring queries and future video."""
import numpy as np

norm = np.linalg.norm


def motion_evidence(state, info):
    chain = info["track"]
    vel = np.asarray(state.velocity_px_s)
    speed = float(norm(vel))
    steps = chain["steps"]
    speeds = []
    if chain["complete"]:
        speeds = [float(norm(d)/abs(s["dt_s"])) for d,s in
                  zip(np.diff(chain["centers_px"],axis=0),steps)]
    trusted = (info["identity"] in ("consistent","rejected_anchor_switch")
               and len(speeds)>=2 and all(s["quality"] in ("agreement","rigid","template") for s in steps))
    # One very slow estimate alone is weak evidence when the anchor is lost.
    decel = trusted and speeds[-2]>20 and speeds[-1]<.60*speeds[-2]
    quiet = trusted and speeds[-1]<12 and speed<15
    return dict(observed_speeds_px_s=speeds,cut_speed=speed,reliable=trusted,
                observed_braking=bool(decel or quiet),velocity=vel.tolist())


def assess(item, result, cue):
    t=result[1][2]
    xy=result[2]
    dist=norm(np.diff(xy,axis=0),axis=1)
    first=int(np.searchsorted(t,min(.20,t[-1]) - 1e-8))
    early=int(np.searchsorted(t,min(.10,t[-1]) - 1e-8))
    tail=float(dist[first:].sum())
    length=float(dist.sum())
    late_stop=t[-1]>.28 and tail<1.
    events=item["geometry"]["interaction"]["events"]
    contact=any(e["kind"]=="push" and e["time_s"]<=.2 for e in events)
    unexpected=bool(late_stop and cue["reliable"] and not cue["observed_braking"]
                    and cue["cut_speed"]>=22 and not contact)
    # This is an explicitly separate cut consistency cost, never a held-out score.
    penalty=3. if unexpected else 0.
    if cue["reliable"] and cue["cut_speed"]>=18:
        if (xy[early]-xy[0])@cue["velocity"]<0:
            penalty+=2.
    # Under weak historical support, compare displacement to an observation-scaled
    # time window. Long excursions are costly but a full stop is not imposed.
    window=.10 if not cue["reliable"] or cue["observed_braking"] else .20
    target=cue["cut_speed"]*window
    fallback=abs(length-target) + max(0., length-40.) + penalty
    item.update(tail_px=tail,path_px=length,unsupported_stop=unexpected,early_stop=bool(late_stop),
                cut_penalty=penalty,fallback_cost=float(fallback))
    if item.get("score") is not None:
        item["rank_cost"]=float(item["score"]+penalty)


def rank(eligible):
    verified=sorted((x for x in eligible if x.get("score") is not None),
                    key=lambda x:x["rank_cost"])
    if not verified:
        fallback=min(eligible,key=lambda x:x["fallback_cost"])
        return [],fallback["id"],"motion_fallback"
    limit=verified[0]["rank_cost"]+1.
    shortlist=[x for x in verified if x["rank_cost"]<=limit]
    return shortlist,shortlist[0]["id"],"prefix_score"


def geometry_ok(candidate,reference):
    return (candidate["max_proxy_overlap_m"] <= reference["max_proxy_overlap_m"]+.002
            and candidate["floor_clamped_knots"] <= reference["floor_clamped_knots"])

