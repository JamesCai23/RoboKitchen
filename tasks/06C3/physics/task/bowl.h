// Shared 1.2 mm spun steel section. Contact is with the closest point
// on the base, tapered skirt or rolled lip, in the measured moving frame.
// Inputs source site and azimuth. Per particle outputs are tick integrals.
struct Hit {
 double normal,up,sliding,gap,px,py,pz,nx,ny,nz,link,now;
};
static_assert(sizeof(Hit)==12*8);
struct Bowl{
 int source;
 double c,s,C,S;
 B &b,&src;
 Hit *hits;
 Bowl(B *body,double *ctl,Hit *samples):
 source(int(ctl[0])),c(cos(ctl[1])),s(sin(ctl[1])),
 C(cos(body[23].theta)),S(sin(body[23].theta)),
 b(body[23]),src(body[max(0,int(ctl[0]))]),hits(samples){}
 void collide(int idx,P &a,bool local,double dt){
  // The free ladle uses a vessel frame during carry and emptying only.
  double X=a.x,Y=a.y,Z=a.z;
  if(!local){X+=src.x-b.x;Y+=src.y-b.y;Z+=src.z-b.z;}
  if(abs(Z)>.13 || hypot(X,Y)>b.r+a.l+a.r+.01)return;
  const double flat=.029, half=.00060;
  double dr=b.r-flat,h=b.h,inv=1/(dr*dr+h*h);
  int steps=a.l>0?4:0;
  double ax=cos(a.a),ay=sin(a.a);
  for(int g=-steps;g<=steps;g++){
   double off=steps?a.l*g/steps:0,dx=X+ax*off,dy=Y+ay*off;
   double x=dx,y=dy,z=Z;
   if(!local){
    double u=c*dx+s*dy;
    x=C*u-S*Z;y=-s*dx+c*dy;z=S*u+C*Z;
   }
   double rho=hypot(x,y);
   if(rho>b.r+a.r+half)continue;
   double t=clamp(((rho-flat)*dr+z*h)*inv,0.,1.);
   double R=flat+dr*t,H=h*t;
   if(sq(rho-R)+sq(z-H)>sq(max(0.,rho-flat))+sq(z)){
    R=min(flat,rho);H=0;
   }
   double dist=hypot(rho-R,z-H),depth=a.r+half-dist;
   if(depth<=0 || dist<1.e-10)continue;
   double nx=(rho-R)*x/max(rho,1.e-12)/dist,ny=(rho-R)*y/max(rho,1.e-12)/dist,nz=(z-H)/dist;
   double vx=0,vy=0,vz=0;
   if(!local){
    double u=C*nx+S*nz;
    nz=-S*nx+C*nz;
    double xx=c*u-s*ny;ny=s*u+c*ny;nx=xx;
    vx=b.vx+b.omega*c*(Z-nz*a.r);vy=b.vy+b.omega*s*(Z-nz*a.r);
    vz=b.vz-b.omega*(c*(dx-nx*a.r)+s*(dy-ny*a.r));
   }
   double du=a.u-vx,dv=a.v-vy,dw=a.w-vz;
   double rel=du*nx+dv*ny+dw*nz;
   double dvn=clamp(-rel+min(.032,depth*.07/dt),0.,1.85);
   du-=nx*rel;dv-=ny*rel;dw-=nz*rel;
   double slip=sqrt(du*du+dv*dv+dw*dw);
   double fr=min(1.,(.26+.26*a.damage)*dvn/(slip+1.e-10));
   double shift=min(.002,.88*depth);
   a.x+=nx*shift;a.y+=ny*shift;a.z+=nz*shift;
   X+=nx*shift;Y+=ny*shift;Z+=nz*shift;
   a.u+=dvn*nx-du*fr;a.v+=dvn*ny-dv*fr;a.w+=dvn*nz-dw*fr;
   double J=.001*a.m*dvn;
   Hit &hit=hits[idx];
   hit.normal+=J;hit.up+=J*nz;hit.sliding+=.001*a.m*fr*slip*slip;
   if(depth>hit.gap){
    hit.gap=depth;hit.px=dx-nx*dist;hit.py=dy-ny*dist;hit.pz=Z-nz*(dist+shift);
    hit.nx=nx;hit.ny=ny;hit.nz=nz;
   }
   if(nz>.25&&J>0)hit.now+=J*nz;
   b.slip+=.001*a.m*fr*slip*slip;
   if(dvn>.22)b.hit+=J;
  }
 }
 // Propagate load through real supporting grain pairs, only during dip/lift.
 void support(P *p,int n) {
  if(source<0)return;
  for(int i=0;i<n;i++)if(p[i].b==source && hits[i].now>0)hits[i].link=i+1;
  for(int k=0;k<7;k++){
   bool changed=false;
   for(int i=0;i<n;i++){
    const P &a=p[i];
    if(a.b!=source||hits[i].link)continue;
    for(int l=0;l<n;l++){
     const P &d=p[l];
     if(!hits[l].link||d.b!=source||a.z<=d.z+.0008)continue;
     double x=a.x-d.x,y=a.y-d.y,z=a.z-d.z;
     if(z>a.r+d.r+.00035 || hypot(x,y)>a.r+d.r+a.l+d.l+.00035)continue;
     double ax=cos(a.a),ay=sin(a.a),bx=cos(d.a),by=sin(d.a);
     double best=1.;
     for(int g=-1;g<=1;g++){
      double u=x+g*a.l*ax,v=y+g*a.l*ay,h=clamp(u*bx+v*by,-d.l,d.l);
      best=min(best,sq(u-h*bx)+sq(v-h*by));
      u=x-g*d.l*bx;v=y-g*d.l*by;h=clamp(u*ax+v*ay,-a.l,a.l);
      best=min(best,sq(u-h*ax)+sq(v-h*ay));
     }
     if(best+z*z<=sq(a.r+d.r+.00035)){hits[i].link=l+1;changed=true;break;}
    }
   }
   if(!changed)break;
  }
 }
};
