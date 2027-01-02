from .batch import *

# Only recording is filtered. Keep the same thermal integration boundaries
# even where the existing native simmer witnesses are reused.
RECHECK={
 'cook':set('reset press fold wilted rice_pickup charge tilt garnish withdraw release'.split()),
 'hard':set('reset press fold wilted release'.split()),
 'long':set('reset wilted release'.split())}

class Cook:
 def __init__(self,backend,mode,case,out,preview=None):
  self.b=Batch()
  self.native=backend
  self.mode=mode
  self.case=case
  self.out=out
  self.windows=[]
  self.history=[]
  self.active=None
  self.start=time.monotonic()
  self.preview=preview
  self.trace=[]
  self.critical=False
