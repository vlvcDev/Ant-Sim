"""Read-only seeded audit of pre-capture Ore Siege warrior leads."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
from math import hypot, isfinite

from reel_cave_layouts import select_cave_layout
from reel_flash_flood import OPENING_TRAFFIC_SECONDS, flood_roll
from reel_hybrid import OreSiege
from reel_pool import choose_random_pools, roll_pool_sizes
from reel_timing import FPS


class AuditRace(OreSiege):
    def __init__(self, seed):
        self.count_births = [0]*4
        self.combat_losses = [0]*4
        self.worker_combat_losses = [0]*4
        self.attacking_losses = [0]*4
        self.first_ore = [None]*4
        super().__init__(seed,hero_event=True,cave_in_event=True,
                         cave_layout=select_cave_layout(seed,"auto",ore_siege=True,fortress_layout=None))
        self.count_births = [0]*4  # The base constructor's temporary units are replaced.
        counts = self._warrior_population()
        assert not any(counts[i] for i in range(4))

    def _keep_ant(self, ant):
        if not ant.worker:
            self.count_births[ant.colony["id"]]+=1
        return super()._keep_ant(ant)

    def _deliver(self, ant, site):
        accepted=super()._deliver(ant,site)
        index=ant.colony["id"]
        if accepted and self.first_ore[index] is None:
            self.first_ore[index]=self.tick
        return accepted

    def _record_defeat(self, attacker, victim):
        loser=victim.colony["id"]
        if victim.worker:
            self.worker_combat_losses[loser]+=1
        else:
            self.combat_losses[loser]+=1
            # The defender was standing in its own damage-bonus territory
            # when it killed the invading warrior.
            if any(f.owner==attacker.colony["id"]
                   and hypot(attacker.x-f.center[0],attacker.y-f.center[1])<=f.radius
                   for f in self.forts):
                self.attacking_losses[loser]+=1
        super()._record_defeat(attacker,victim)


def qualifying_pair(population):
    leader,runner,*_ = sorted(range(4),key=lambda i:(-population[i],i))
    head=population[leader]
    next_=population[runner]
    if head>=12 and head-next_>=6 and 2*head>=3*next_:
        return leader,runner
    return None


def explain(snapshot, pair):
    leader,runner=pair
    def gap(key):
        return snapshot[key][leader]-snapshot[key][runner]
    ore=gap("ore")
    special=gap("special")
    combat=-gap("combat")
    other=-gap("other")
    net=gap("army")
    assert ore+special+combat+other==net
    contributions=dict(ore=ore,combat=combat,special=special,other=other)
    supported=sum(max(0,value) for value in contributions.values())
    kind,value=max(contributions.items(),key=lambda x:x[1])
    if 5*value < 3*supported:
        kind="mixed"
    return dict(second=snapshot["second"],leader=leader,runner=runner,net=net,
                kind=kind,contributions=contributions,army=snapshot["army"],details=snapshot)


def snapshot(race):
    counts=race._warrior_population()
    army=tuple(counts[i] for i in range(4))
    ore=tuple(race.ore_delivered)
    special=tuple(n-o for n,o in zip(race.count_births,ore))
    other=tuple(n-a-k for n,a,k in zip(race.count_births,army,race.combat_losses))
    assert min(*special,*other)>=0
    return dict(second=race.tick//FPS,army=army,ore=ore,special=special,other=other,
                combat=tuple(race.combat_losses),home_defender_kills=tuple(race.attacking_losses),
                worker_combat=tuple(race.worker_combat_losses),
                held=tuple(race.fort_count(i) for i in range(4)))


def audit(seed):
    race=AuditRace(seed)
    # Path distances are symmetric on the intact, unweighted cave. Query
    # from vein cells into home goals to reuse the setup's home route grids.
    access=[sorted(race.map.path_length(vein["position"],tuple(map(int,center)))
                   for vein in race.food)[:3] for center in race.centers]
    assert all(isfinite(d) for group in access for d in group)
    flood=bool(flood_roll(seed) and roll_pool_sizes(seed))
    opening=tuple(map(tuple,race.cave)) if flood else ()
    stop=OPENING_TRAFFIC_SECONDS*FPS
    traffic=Counter()
    first_home=None
    first_camp=None
    home_marker_tick=None
    snapshots=[]
    after={}
    onset=None
    locked=None
    while not race.finished and race.tick<150*FPS:
        race.step()
        if flood and race.tick<=stop:
            if race.tick%4==0:
                traffic.update((int(a.x),int(a.y)) for a in race.ants)
            if race.tick==stop:
                race.configure_flood(choose_random_pools(opening,race.forts,race.food,traffic,seed))
        if first_camp is None and race.recruited:
            first_camp=race.recruited[0]
        if first_home is None:
            if race.taken and race.taken[-1][0]==race.tick:
                first_home=next((event for event in race.taken
                                 if event[0]==race.tick and race.forts[event[3]].home),None)
                if first_home is not None:
                    home_marker_tick=race.tick
            if first_home is None and race.trapped_nests and race.trapped_nests[-1].tick==race.tick:
                trap=race.trapped_nests[-1]
                if race.forts[trap.site].home:
                    first_home=(trap.tick,None,trap.defender,trap.site)
                    home_marker_tick=race.tick
        if home_marker_tick is not None:
            age=race.tick-home_marker_tick
            if age in (0,5*FPS,10*FPS):
                after[str(age//FPS)]=snapshot(race)
        if home_marker_tick is None and race.tick%FPS==0:
            snap=snapshot(race)
            snapshots.append(snap)
            if locked is None:
                pair=qualifying_pair(snap["army"])
                if pair is None:
                    onset=None
                elif onset is None or onset["leader"]!=pair[0]:
                    onset=explain(snap,pair)
                elif snap["second"]-onset["second"]>=3:
                    locked=onset
    winner,=race.leaders() if race.finished else (None,)
    first_capture=next(((tick,owner) for tick,owner,_,site in race.taken
                        if race.forts[site].home),None)
    sweep=bool(first_capture and winner==first_capture[1]
               and not any(tick>=first_capture[0] and old==winner
                           for tick,_,old,_ in race.taken))
    return dict(seed=seed,finish=race.tick/FPS,winner=winner,first_home=first_home,
                first_camp=first_camp,opening_lead=locked,snapshots=snapshots,
                first_ore=race.first_ore,home_distance=[group[0] for group in access],
                home_three=access,sweep=sweep,after_home=after)


def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--start",type=int,default=12017100)
    parser.add_argument("--count",type=int,default=48)
    parser.add_argument("--include",type=int,nargs="*",default=[])
    parser.add_argument("--jobs",type=int,default=6)
    parser.add_argument("--output",required=True)
    args=parser.parse_args()
    seeds=list(dict.fromkeys([*args.include,*range(args.start,args.start+args.count)]))
    if not seeds:
        parser.error("select at least one seed")
    with open(args.output,"w",encoding="utf-8") as out:
        first=audit(seeds[0])
        out.write(json.dumps(first,allow_nan=False)+"\n")
        out.flush()
        print(f"1/{len(seeds)} seed {first['seed']}",flush=True)
        with ProcessPoolExecutor(max_workers=args.jobs) as pool:
            for n,row in enumerate(pool.map(audit,seeds[1:]),2):
                out.write(json.dumps(row,allow_nan=False)+"\n")
                out.flush()
                print(f"{n}/{len(seeds)} seed {row['seed']}",flush=True)


if __name__=="__main__":
    main()
