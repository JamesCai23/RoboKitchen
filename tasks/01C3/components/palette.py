"""Selected Spec.surfaces vertex material evaluated without rebuilding solids.

The live adapter always animates skin on the measured rigid stations, never
on the scripted centre line. Colour, roughness and opacity depend on the
angle grid, material cells and per-specimen constants only. Keep calculations
in float64 until the original USD casts and preserve both cap vertices.
"""
from types import SimpleNamespace
import numpy as np
from _rk_selected_01C3.anatomy import Spec,anglegrid

def caps(v):
    return np.concatenate((v.reshape((-1,)+v.shape[2:]),v[[0,-1]].mean(axis=1)))

def mat(rgb,roughness,opacity):
    return SimpleNamespace(rgb=caps(np.clip(rgb,.004,1)),roughness=roughness,opacity=opacity)

class Palette:
    def __init__(self,i):
        p=Spec(i)
        s=np.linspace(0,1,109)[:,None];a=anglegrid(56)
        u=np.interp(s,p.seam,np.arange(7))+.09*np.cos(a+.21)+.028*np.sin(4*a+s*11)
        self.seg=np.floor(u).astype(int).clip(0,5)
        self.side=(np.sin(a)>0).astype(int)
        self.raw=np.array([.337,.364,.359])*p.tint
        band=np.exp(-np.square(np.sin(np.pi*u)/.216))
        self.red=.56*band+.36*s**3+.26*np.maximum(-np.cos(a),0)
        self.brown=np.clip((abs(np.sin(a))-.43)*2.3,0,1)
        self.crust=.52+.32*np.sin(61*s-5*a+p.phase[2])+.23*np.cos(13*a-89*s)
        stria=np.sin(28*a+10*s+2*np.sin(5*a+s*14))*.024+np.sin(213*s+3*a)*.018
        f=self.freckle=.5*np.sin(99*s+11*a+p.phase[2])+.33*np.sin(271*s+22*a)+.19*np.cos(14*a+18*s)
        m=self.marbling=(.5+.5*np.cos(27*s+3*a+p.phase[4]))*(.5+.5*np.sin(9*a-61*s))
        self.pigment=.32*m+.1*np.maximum(f,0)+.32*band+.21*np.maximum(0,s-.63)
        self.strength=1+(stria+.078*f+.043*np.sin(8*a-26*s)-.14*band)[...,None]
        arc=np.sin(.5*(a-np.pi-.04*np.cos(19*s)))
        self.recess=np.exp(-(arc/.143)**2)
        border=np.exp(-((abs(arc)-.186)/.061)**2)
        ridge=np.exp(-((np.sin(a*3+5.5*s+1.6*np.cos(9*s)))/.2)**2)
        cords=np.cos(152*s+6.4*np.sin(4*a)+2*np.cos(8*s+p.phase[5]))
        self.ridge=(.125*border+.054*ridge+.034*cords)[...,None]
        ice=.5+.5*np.cos(102*s+5*a+np.sin(89*s+4.2*a+p.phase[1]))
        self.ice=.07+.083*ice[...,None]
        self.u=np.linspace(.003,.98,37)[:,None]
        self.grid=(np.arange(6)+.5)/6
        self.tint=[]
        u=np.linspace(0,1,26)[:,None];q=anglegrid(18)
        for j in range(-2,3):
            tint=1-.54*u**3-.30*np.abs(np.sin(5*np.cos(q)+u))**12+.09*np.sin(21*u+j)+.11*np.sin(5*q+u*3+p.phase[3])
            self.tint.append(tint[...,None])
    def material(self,k,i,parts):
        seg,side=self.seg,self.side
        gloss=np.clip(k.oil[i]/.000048,0,1)[seg,side]
        wet=(k.water[i]/k.water0[i])[seg,side]
        cooked=k.set[i,seg,4*side]
        protein=np.array([.981,.939,.868])
        blush=np.array([.949,.218,.057])
        red=np.clip(self.red*(.23+.77*cooked),0,.86)
        colors=self.raw+(protein-self.raw)*cooked[...,None]
        colors+=(red*(1-.21*cooked))[...,None]*(blush-colors)
        browning=k.brown[i,seg,side]*self.brown
        crust=np.clip(self.crust*browning,0,1)
        colors+=crust[...,None]*(np.array([.53,.184,.033])-colors)
        pigment=self.pigment*(.34+.66*cooked)
        colors+=(blush-colors)*(pigment*(1-.36*cooked))[...,None]
        colors+=np.array([.07,.085,.091])*np.maximum(0,.92-.8*cooked-self.marbling)[...,None]
        colors*=self.strength
        colors+=np.clip((crust-.08)*2.7,0,.9)[...,None]*(np.array([.365,.115,.022])-colors)
        colors+=((.83-cooked*.6)*self.recess)[...,None]*([.113,.087,.069]-colors)
        colors+=self.ridge*([.963,.833,.734]-colors)
        colors+=((1.-cooked)*(.4+.6*self.marbling))[...,None]*[-.036,.011,.047]
        colors+=(1.-cooked[...,None])*self.ice*([.546,.631,.613]-colors)
        def prepend(v):return np.concatenate([v[:1],v])
        rough=np.clip(.307-.14*wet-.072*gloss+.11*crust+.063*self.freckle,.075,.46)
        body=mat(np.concatenate([colors[:1]*1.11,colors]),caps(prepend(rough)),caps(prepend(.71+.29*cooked)))
        mean=k.set[i].mean(1)
        co=np.interp(self.u,self.grid,mean)
        shade=np.array([.555,.438,.369])+co[...,None]*np.array([.324,.37,.34])
        first=parts[1][0]
        fibre=SimpleNamespace(rgb=caps(np.broadcast_to(np.clip(shade,.004,1),(37,9,3))),
                              roughness=first.roughness,opacity=first.opacity)
        hot=mean[-1]
        col=np.array([.39,.143,.121])+hot*np.array([.49,.019,-.079])
        out=[body]+[fibre]*7+[parts[8][0]]
        for n,tint in enumerate(self.tint,9):
            out.append(mat(col*tint,parts[n][0].roughness,caps(np.broadcast_to(.67+.22*hot,(26,18)))))
        return out
