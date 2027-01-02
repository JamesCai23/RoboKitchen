// Separating-axis test against each steel paddle. Resolve complete segments,
// including the coated diameter. The local boxes enclose the rounded corners.
inline V cross(V a,V b){return {a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x};}
inline bool repel(V &a,V &b,V centre,V h,double radius,V &delta){
 V u=(a+b)*.5-centre,d=(b-a)*.5;
 if(abs(u.x)>h.x+radius+abs(d.x)||abs(u.y)>h.y+radius+abs(d.y)||abs(u.z)>h.z+radius+abs(d.z))return false;
 double depth=1.;V n={};
 V axes[]={{0,1,0},{0,0,1},{1,0,0},{0,d.z,-d.y},{-d.z,0,d.x},{d.y,-d.x,0}};
 for(V m:axes){
    if(m.n2()<1.e-20)continue;
    m=m*(1./sqrt(m.n2()));
    double dist=dot(u,m);
    double pen=h.x*abs(m.x)+h.y*abs(m.y)+h.z*abs(m.z)+radius+abs(dot(m,d))-abs(dist);
    if(pen<=0.)return false;
    if(pen<depth){depth=pen;n=m*(dist>0.?1.:-1.);}
 }
 delta=n*(depth+.00001);
 a=a+delta;b=b+delta;
 return true;
}

extern "C" void jaws(int n,V *x,V *v,double *frame,double *r,double dt,double *out){
 V c={frame[0],frame[1],frame[2]};
 double cs=cos(frame[3]),sn=sin(frame[3]),w=frame[4],mass=frame[5]/(N*n);
 for(int k=0;k<n;k++){
    V p[N],prev[N];
    bool near=false;
    for(int j=0;j<N;j++){
       V d=x[k*N+j]-c;
       p[j]=prev[j]=V{cs*d.x+sn*d.y,cs*d.y-sn*d.x,d.z};
       near|=(abs(p[j].x)<.055 && abs(p[j].y)<w+.036 && d.z>-.036 && d.z<.125);
    }
    if(!near)continue;
    for(int it=0;it<16;it++){
       bool changed=false;
       for(int i=0;i<N-1;i++){
          V &a=p[i],&b=p[i+1];
          if(min(a.z,b.z)>.10||max(a.z,b.z)<-.015)continue;
          double radius=max(r[k*N+i],r[k*N+i+1])+.000012;
          for(int sign:{-1,1}){
             V dp;
             // Rolled end, then the tapered arm leading up to the pivot.
             for(int part:{0,1}){
                V mid=part?V{0,sign*(w+.006),.057}:V{0,sign*w,.007};
                V half=part?V{.004,.006,.038}:V{.0275,.0033,.0175};
                if(!repel(a,b,mid,half,radius,dp))continue;
                changed=true;
                double move=sqrt(dp.n2());
                double J=2.*move*mass/dt;
                out[0]+=J;out[1]++;out[2]=max(out[2],move);
                out[sign<0?3:4]+=J;
                out[5]+=(cs*dp.x-sn*dp.y)*2.*mass/dt;
                out[6]+=(sn*dp.x+cs*dp.y)*2.*mass/dt;
                out[7]+=dp.z*2.*mass/dt;
             }
          }
       }
       if(!changed)break;
    }
    for(int j=0;j<N;j++){
       V d=p[j]-prev[j];
       V fix={cs*d.x-sn*d.y,sn*d.x+cs*d.y,d.z};
       int i=k*N+j;
       x[i]=x[i]+fix;
       v[i]=(v[i]+fix*(.35/dt)).lim(2.3);
    }
 }
}
