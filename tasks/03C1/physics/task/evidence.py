class Evidence:
    def step(self):
        hits={};c_bowl=w.cook.bowl
        for i,n in enumerate(w.names):
            impulse=np.linalg.norm(w.contact[i])*0.05
            if impulse>max(.00035,w.m[i]*.57) and np.linalg.norm(w.contact[i]-self.previous[i])>.035:
                hits[(n,'bowl' if c_bowl.near(w.pos[i]) else 'board' if w.pos[i,1]<.15 else 'skillet')]=(impulse,ORIGIN+w.pos[i])
        self.previous=w.contact.copy()
        c=w.cook
        slide=np.linalg.norm(w.vel[:,:2],axis=1)*np.linalg.norm(w.contact,axis=1)
        si=int(np.argmax(slide))
        signals={'sizzle':(ORIGIN+PAN,min(.065,max(0,c.sizzle)*.00024)),
                 'bubbling':(ORIGIN+PAN,min(.059,max(0,c.bubble_w)*.00025)),
                 'tap':(ORIGIN+c.jet if c.flow else ORIGIN+w.pos[w.index['skimmer']],
                        min(.07,c.flow*.001+c.intake.get('draw_ml',0)*.019+c.dip_speed*.068)),
                 'cut':(ORIGIN+w.pos[w.index['knife']],min(.08,w.knife_work*15)),
                 'scrape':(ORIGIN+w.pos[si],min(.045,max(0,slide[si]-.005)*.10))}
        self.micro.advance(.05,self.eye,0.,hits,signals)
        if not self.win:return
