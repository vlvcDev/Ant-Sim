"""Paired headless Ore Siege balance trial. Uses the default event rules."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json

from reel_cave_layouts import select_cave_layout
from reel_flash_flood import OPENING_TRAFFIC_SECONDS, flood_roll
from reel_hybrid import OreSiege
from reel_pool import choose_random_pools, roll_pool_sizes
from reel_timing import FPS

CHECKS = (10,15,20,30)


def audit(seed, home_muster):
    race=OreSiege(seed,home_muster=home_muster,hero_event=True,cave_in_event=True,cave_layout=select_cave_layout(seed,"auto",ore_siege=True,fortress_layout=None))
    flood=bool(flood_roll(seed) and roll_pool_sizes(seed))
    opening=tuple(map(tuple,race.cave)) if flood else ()
    stop=OPENING_TRAFFIC_SECONDS*FPS
    traffic=Counter()
    positions={}
    largest_ratio_lead={}
    capture_started=None
    while not race.finished and race.tick<150*FPS:
        race.step()
        if flood and race.tick<=stop:
            if race.tick%4==0:
                traffic.update((int(a.x),int(a.y)) for a in race.ants)
            if race.tick==stop:
                race.configure_flood(choose_random_pools(opening,race.forts,race.food,traffic,seed))
        if race.tick%FPS==0:
            count=Counter(a.colony["id"] for a in race.ants if not a.worker)
            surviving=tuple(race.leaders())
            armies=tuple(count[i] for i in range(4))
            if race.tick//FPS in CHECKS:
                positions[race.tick//FPS]=armies
            if race.tick>=20*FPS and len(surviving)>=2:
                strongest=max(armies)
                for team in surviving:
                    if strongest>=12 and strongest>=1.5*armies[team] and strongest-armies[team]>=6:
                        largest_ratio_lead.setdefault(team,race.tick)
        if capture_started is None and (race.recruited or race.taken):
            capture_started=race.tick
    alive=tuple(race.leaders())
    winner=alive[0] if race.finished and len(alive)==1 else None
    home_captures=[(when,owner,old,index) for when,owner,old,index in race.taken
                   if race.forts[index].home]
    first=home_captures[0] if home_captures else None
    later_loss=bool(first and any(when>=first[0] and old==first[1]
                                  for when,_,old,_ in race.taken))
    swept=bool(first and winner==first[1] and not later_loss)
    lead20=positions.get(20)
    clear20=None if not lead20 or max(lead20)==0 or lead20.count(max(lead20))>1 else lead20.index(max(lead20))
    return dict(seed=seed,finish=race.tick/FPS,winner=winner,first_home=first,
                sweep=swept,won_after_clear_trail=winner in largest_ratio_lead,
                lead20=clear20,lead20_won=winner is not None and winner==clear20,
                first_site=capture_started,armies=positions,home_captures=home_captures,
                ore=list(race.ore_delivered),hero=bool(race.hero_arrival),
                native=bool(race._kernels and race._kernels.native_tick))


def paired(seed):
    return {"seed":seed,"current":audit(seed,False),"muster":audit(seed,True)}


def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--start",type=int,default=12017100)
    parser.add_argument("--count",type=int,default=48)
    parser.add_argument("--jobs",type=int,default=6)
    parser.add_argument("--include",type=int,nargs="*",default=[])
    parser.add_argument("--output",required=True)
    args=parser.parse_args()
    seeds=list(dict.fromkeys([*args.include,*range(args.start,args.start+args.count)]))
    # Warm up kernels once in the parent before forking, when available.
    with open(args.output,"w",encoding="utf-8") as out:
        first=paired(seeds[0])
        out.write(json.dumps(first)+"\n")
        out.flush()
        print(f"1/{len(seeds)} seed {first['seed']}",flush=True)
        with ProcessPoolExecutor(max_workers=args.jobs) as pool:
            for n,row in enumerate(pool.map(paired,seeds[1:]),2):
                out.write(json.dumps(row)+"\n")
                out.flush()
                print(f"{n}/{len(seeds)} seed {row['seed']}",flush=True)


if __name__=="__main__":
    main()
