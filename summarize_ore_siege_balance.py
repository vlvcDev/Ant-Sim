"""Summarize the predetermined Ore Siege balance batch without counting ties as wins."""

import argparse
from math import sqrt
import json
from pathlib import Path
from random import Random
from statistics import mean

from reel_timing import FPS


def load(path):
    return {row["seed"]: row for line in Path(path).read_text().splitlines()
            if line.strip() for row in (json.loads(line),)}


def unique_leader(counts):
    leaders = [i for i,n in enumerate(counts) if n == max(counts)]
    return leaders[0] if len(leaders)==1 else None


def wilson(successes,n):
    if not n:
        return None
    z = 1.96
    p = successes/n
    half = z*sqrt(p*(1-p)/n+z*z/(4*n*n))
    base = p+z*z/(2*n)
    return [round((base+sign*half)/(1+z*z/n),4) for sign in (-1,1)]


def paired_interval(deltas, *, seed=55903):
    if not deltas:
        return None
    rng = Random(seed)
    draws = sorted(mean(rng.choices(deltas,k=len(deltas))) for _ in range(5000))
    return dict(mean=round(mean(deltas),3),ci95=[round(draws[i],3) for i in (125,4874)])


def early(rows):
    summary = {}
    for sec in ("10","15","20"):
        for measure in ("births","alive"):
            visible = [r for r in rows if r["winner"] is not None and sec in r["early"]]
            leaders = [(r,unique_leader(r["early"][sec][measure])) for r in visible]
            tested = [(r,l) for r,l in leaders if l is not None]
            successes = sum(r["winner"]==l for r,l in tested)
            two_plus = [(r,l) for r,l in tested
                        if sorted(r["early"][sec][measure])[-1]-sorted(r["early"][sec][measure])[-2]>=2]
            summary[sec+"s-"+measure] = dict(wins=successes,unique=len(tested),
                                            ties=len(visible)-len(tested),ci95=wilson(successes,len(tested)),
                                            two_plus_wins=sum(r["winner"]==l for r,l in two_plus),
                                            two_plus_total=len(two_plus))
    return summary


def paired(control,experiment):
    matched = [(control[k],experiment[k]) for k in sorted(control.keys()&experiment.keys())]
    pairs = [(a,b) for a,b in matched if None not in (a["winner"],b["winner"])]
    changed = sum(a["winner"]!=b["winner"] for a,b in pairs)
    # Use control rankings for both sides, so the intervention cannot redefine
    # which teams count as underdogs. Exclude ties across the midpoint.
    bottom_two = []
    control_leaders = []
    for a,b in pairs:
        if "15" not in a["early"]:
            continue
        counts = a["early"]["15"]["births"]
        rank = sorted(range(4),key=counts.__getitem__)
        if counts[rank[1]]<counts[rank[2]]:
            bottom_two.append((a,b,rank[:2]))
        leader = unique_leader(counts)
        if leader is not None:
            control_leaders.append((a,b,leader))
    rate = lambda r,key: sum(r[key])*60*FPS/r["tick"]
    doses = [len(b["danger"]) for _,b in matched]
    return dict(attempted=len(matched),conclusive=len(pairs),
                control_censored=sum(a["winner"] is None for a,_ in matched),
                experiment_censored=sum(b["winner"] is None for _,b in matched),
                changed_winners=changed, matches_with_suppression=sum(n>0 for n in doses),
                activations=sum(doses),
                control_15s_leader=dict(n=len(control_leaders),
                    wins_off=sum(a["winner"]==lead for a,b,lead in control_leaders),
                    wins_on=sum(b["winner"]==lead for a,b,lead in control_leaders)),
                bottom_two=dict(n=len(bottom_two),wins_off=sum(a["winner"] in group for a,b,group in bottom_two),
                                wins_on=sum(b["winner"] in group for a,b,group in bottom_two),
                                ore_delta_per_match=paired_interval([sum(b["ore"][i]-a["ore"][i] for i in group)
                                                                     for a,b,group in bottom_two])),
                ore_per_minute=dict(off=round(mean(rate(a,"ore") for a,b in pairs),2),
                                    on=round(mean(rate(b,"ore") for a,b in pairs),2),
                                    delta=paired_interval([rate(b,"ore")-rate(a,"ore") for a,b in pairs])),
                combat_worker_losses_per_minute=dict(off=round(mean(rate(a,"worker_losses") for a,b in pairs),2),
                    on=round(mean(rate(b,"worker_losses") for a,b in pairs),2),
                    delta=paired_interval([rate(b,"worker_losses")-rate(a,"worker_losses") for a,b in pairs])),
                seconds_delta=paired_interval([(b["tick"]-a["tick"])/FPS for a,b in pairs]))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("control")
    p.add_argument("experiment")
    args=p.parse_args()
    c,e=load(args.control),load(args.experiment)
    print(json.dumps(dict(early=early(c.values()),paired=paired(c,e)),indent=2))
