"""Single writer for the kitchen and render product. No Kit calls on workers."""
from concurrent.futures import Future, ThreadPoolExecutor
from queue import Queue
from threading import get_ident

class KitchenLane:
    def __init__(self):
        self.owner=get_ident()
        self.requests=Queue(maxsize=3)

    def run(self,control,*args):
        def solve():
            try:return control(*args)
            finally:self.requests.put(None)
        with ThreadPoolExecutor(1,thread_name_prefix='caesar_control') as pool:
            job=pool.submit(solve)
            while True:
                request=self.requests.get()
                if request is None:break
                self.execute(*request)
            return job.result()

    @staticmethod
    def execute(receipt,action,args):
        try:receipt.set_result(action(*args))
        except BaseException as exc:receipt.set_exception(exc)

    def send(self,action,*args):
        receipt=Future()
        if get_ident()==self.owner:self.execute(receipt,action,args)
        else:self.requests.put((receipt,action,args))
        return receipt

    def call(self,action,*args):
        return self.send(action,*args).result()
