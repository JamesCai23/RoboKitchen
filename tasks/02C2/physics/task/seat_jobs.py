"""Four private CPU surfaces, each bound to a different physical core."""
from concurrent.futures import ThreadPoolExecutor
from itertools import cycle
import os
def workers(role='RAMEN_SEAT'):
    pool=[int(s)for s in os.getenv(role,'').split(',') if s]
    order=cycle(pool)
    def local():
        if pool:os.sched_setaffinity(0,{next(order)})
    return ThreadPoolExecutor(max_workers=2 if role=='RAMEN_OPTICS' else 4,initializer=local,thread_name_prefix=role)
