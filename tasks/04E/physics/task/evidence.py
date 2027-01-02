class Sound:
    """Stereo damped surface modes driven by measured impact energy and cutting work."""
    def __init__(self):
        self.tail=np.zeros((4800,2));self.rng=np.random.default_rng(404)
    def block(self,start,events):
        buf=np.zeros((7200,2));buf[:4800]=self.tail
        for t,kind,energy,x in events:
            pos=int(np.clip(round((t-start)*48000),0,2400))
            time_s=np.arange(2400)/48000
            amp=min(.48,np.sqrt(max(energy,0))*(7 if kind=='impact' else 17))
            if kind=='impact':
                wavelet=(np.sin(2*np.pi*535*time_s)+.45*np.sin(2*np.pi*1486*time_s))*np.exp(-time_s*140)
            else:
                noise=self.rng.standard_normal(2400)
                wavelet=(.6*np.sin(2*np.pi*1190*time_s)+.48*np.diff(noise,prepend=0))*np.exp(-time_s*510)
            pan=np.clip((x-1.61)/.61,.04,.96)
            for ch,gain in enumerate([np.sqrt(1-pan),np.sqrt(pan)]):
                delay=round((pan if ch==0 else 1-pan)*19)
                buf[pos+delay:pos+delay+2400,ch]+=amp*gain*wavelet
        self.tail=buf[2400:].copy()
        return np.rint(np.clip(buf[:2400],-1.,1.)*32767).astype('<i2')
