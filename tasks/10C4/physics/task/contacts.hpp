// Wet rod vs. a finite steel capsule. For a span AB take the minimum
// over the infinite side (if inside), both ends and both rounded caps.
inline double dot(V a,V b){return a.x*b.x+a.y*b.y+a.z*b.z;}
inline V axis_gap(V p,double h){
 p.z-=clamp(p.z,0.,h);return p;
}
inline V closest(V a,V b,double h,double &t){
 V e=b-a;
 double s=1./max(1.e-20,e.n2());
 double u=clamp(-(a.x*e.x+a.y*e.y)/max(1.e-20,e.x*e.x+e.y*e.y),0.,1.);
 t=u;
 V d=axis_gap(a+e*u,h);
 for(double v:{clamp(-dot(a,e)*s,0.,1.),clamp((h*e.z-dot(a,e))*s,0.,1.)}){
   V q=axis_gap(a+e*v,h);
   if(q.n2()<d.n2()){t=v;d=q;}
 }
 return d;
}

// A segment attached at a stationary contact must leave into the
// supporting half-space. For a sliding contact distribute normal impulse
// by the two barycentric weights. Recheck adjacent spans after each pass.
inline bool separate(V& a,V& b,V origin,double h,double radius,bool fixedA,bool fixedB,V& J,double& total){
 double t;
 V u=a-origin,w=b-origin;
 if(min(u.z,w.z)>h+radius || max(u.z,w.z)<-radius ||
    min(u.x,w.x)>radius||max(u.x,w.x)<-radius ||
    min(u.y,w.y)>radius||max(u.y,w.y)<-radius)return false;
 V d=closest(u,w,h,t);
 if(d.n2()>=radius*radius-1.e-14)return false;
 double l=sqrt(d.n2());
 if(fixedA||fixedB){
   V v=axis_gap(fixedA?u:w,h);
   if(v.n2()<(radius+.00012)*(radius+.00012)){
      V n=v*(1./max(1.e-12,sqrt(v.n2())));
      V delta=n*clamp(radius-dot(fixedA?w:u,n)+max(0.,n.z*h),0.,.0025);
      if(delta.n2()<1.e-14)return false;
      if(fixedA)b=b+delta;else a=a+delta;
      J=J+delta;total+=sqrt(delta.n2());
      return true;
   }
 }
 if(l<1.e-12){d=axis_gap(u,h);l=sqrt(d.n2());}
 if(l<1.e-12)return false;
 double x=fixedA?0.:1.-t,y=fixedB?0.:t;
 V move=d*((radius-l)/l/max(1.e-12,x*x+y*y));
 V da=(move*x).lim(.0025),db=(move*y).lim(.0025);
 a=a+da;b=b+db;J=J+da+db;total+=sqrt(da.n2())+sqrt(db.n2());
 return true;
}

inline void prongs(V *p,double *r,int pin,int tine,V *shaft,double *fork,double dt,double mass,double *stats){
 double h=fork[6],R=fork[5];
 V J={};double total=0.;
 // Cache the broad phase for a span until either endpoint moves. The
 // original capsule test and corrections still run in increasing tine order.
 unsigned candidates[N]={};
 bool stale[N];fill_n(stale,N,true);
 for(int it=0;it<24;++it){
    bool active=false;
    for(int j=0;j<N-1;j++){
       V &a=p[j],&b=p[j+1];
       // An unchanged span with no correction on its preceding visit
       // has exactly the same capsule distances, including both caps.
       if(!stale[j])continue;
       if(max(a.z,b.z)<fork[2]-.005||min(a.z,b.z)>fork[2]+h+.005)continue;
       if(stale[j]){
          stale[j]=false;
          unsigned hits=0;
          double rad=R+max(r[j],r[j+1])+.000040;
          for(int u=0;u<int(fork[7]);u++){
             double ax=a.x-shaft[u].x,bx=b.x-shaft[u].x;
             double ay=a.y-shaft[u].y,by=b.y-shaft[u].y;
             if((min(ax,bx)<=rad && max(ax,bx)>=-rad && min(ay,by)<=rad && max(ay,by)>=-rad)
                || (u==tine&&(j==pin||j+1==pin)))hits|=1u<<u;
          }
          candidates[j]=hits;
       }
       unsigned remaining=candidates[j];
       for(int u=0;remaining;){
          u=__builtin_ctz(remaining);
          remaining&=remaining-1;
          bool moved=false;
          bool stick=u==tine&&(j==pin||j+1==pin);
          double rad=stick?r[pin]:max(r[j],r[j+1])+.000040;
          if(stick){
             V n=axis_gap(p[pin]-shaft[u],h)*(1./(R+r[pin]));
             V& q=j==pin?b:a;
             double d=dot(q-p[pin],n)-max(0.,r[j==pin?j+1:j]-rad)-.000018;
             if(d< -1.e-9){
                V fix=n*min(.003,-d);
                q=q+fix;J=J+fix;total+=sqrt(fix.n2());moved=true;
             }
          }else moved=separate(a,b,shaft[u],h,R+rad,j==pin,j+1==pin,J,total);
          if(moved){
             // New contacts with subsequent tines are possible immediately.
             active=true;stale[j]=stale[j+1]=true;
             if(j)stale[j-1]=true;
             remaining=((1u<<int(fork[7]))-1)&(~0u<<(u+1));
          }
       }
    }
    if(!active)break;
    if(pin>=0 && (it==7||it==16||it==22)){
       // A taut span trapped between adjoining prongs can alternate
       // between the two tangents. Keep the anchor, allowing axial slip
       // of the free end to preserve arclength as it turns past a tine.
       for(int j:{pin-1,pin+1}){
          if(j<0||j>=N)continue;
          V a=p[pin],u=p[j]-a;
          double t,scale=1.,L=sqrt(u.n2());
          for(int k=0;k<int(fork[7]);k++)if(k!=tine){
             V x=a-shaft[k];
             double dst=R+max(r[j],r[pin])+.000050;
             if(closest(x,x+u,h,t).n2()<(dst-.00008)*(dst-.00008)){
                // Restrict the outgoing ray to the common clear region
                // about its anchor, then let the next length pass relax it.
                double side=sqrt(x.x*x.x+x.y*x.y);
                double radial=sqrt(u.x*u.x+u.y*u.y);
                scale=min(scale,max(0.,side-dst-.00012)/max(1.e-12,radial));
             }
          }
          if(scale<1.){
             V v=u*scale;
             double dz=sqrt(max(0.,L*L-v.x*v.x-v.y*v.y));
             v.z=(u.z<0. && a.z-fork[2]>dz)?-dz:dz;
             V outward=axis_gap(a-shaft[tine],h)*(1./(R+r[pin]));
             v=v+outward*max(0.,.00010-dot(v,outward));
             V fix=(v-u).lim(.012);
             stale[j]=true;if(j)stale[j-1]=true;
             p[j]=p[j]+fix;J=J+fix;total+=sqrt(fix.n2());
          }
       }
    }
 }
 if(total>0.){
   V impulse=J*(mass/dt);
   stats[9]+=total*mass/dt;
   stats[3]+=impulse.x/dt;stats[4]+=impulse.y/dt;stats[5]+=impulse.z/dt;
 }
}
