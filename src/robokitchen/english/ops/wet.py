"""Water operations. Solids on PhysX, conservative low-order liquid transport."""
from importlib import import_module
M={'02P':'measure','08M':'measure','02M':'filterset','01M':'rescue','08E':'sinkboards'}
def make(key,b,spec):return import_module('.'+M[key], __package__).Action(key,b,spec)
def score(key,rows):return import_module('.'+M[key], __package__).score(key,rows)
