// All distances in m. The force solver and renderer use the same vertices.
// A fillet spreads upward against the vertical inside wall. A garlic clove
// spreads in the plane of the worktop as the slotted press closes.
inline void tissue(double *p, double ratio, double side, double lo, double *r) {
 if(side){
  r[0]=p[0]*pow(ratio,-.19);
  r[1]=p[1]*ratio+side*(sqrt(.062*.062-r[0]*r[0])-.062);
  r[2]=(p[2]+lo)*pow(ratio,-.81)-lo;
 }else{
  r[0]=p[0]/sqrt(ratio);r[1]=p[1]/sqrt(ratio);
  r[2]=(p[2]+lo)*ratio-lo;
 }
}
extern "C" void deform(int n,double *p,double ratio,double side,double lo,double *r){
 for(int k=0;k<n;k++)tissue(p+3*k,ratio,side,lo,r+3*k);
}
// q[60:] contains the actual Skin vertices, in the undeformed body frame.
// 5 = flat of knife against bonded husk, 6 = garlic die, 7 = fork vs bowl.
inline void prepare(Body *b,double *q,double (*a)[5]){
 int mode=q[0],tool=q[1],cell=q[2],axis=mode==7?Y:Z;
 Body &d=b[tool],&f=b[cell];
 double side=q[3],sg=side?side:-1,edge=-1.,gap=1.,pos[3]={},local[3];
 double c=cos(d[R]),s=sin(d[R]),cy=cos(d[H]),sy=sin(d[H]);
 int count=0;
 for(int k=0;k<q[4];k++){
  tissue(q+60+k*3,q[45],side,f[LO],local);
  double dx=f[X]+local[0]-d[X],dy=f[Y]+local[1]-d[Y],dz=f[Z]+local[2]-d[Z];
  double x=dx*cy+dy*sy,y=(dy*cy-dx*sy)*c+dz*s,z=dz*c-(dy*cy-dx*sy)*s;
  double depth=-1;
  if(mode==5 && s>.999 && abs(q[16])<.01 && x>=.025 && x<=.1){
   double h=.022+.012*(x-.025)/.075;
   if(z>=0 && z<=h)depth=y+.00012+(z/h)*(.00069+.00049*(x-.025)/.075);
  }else if(mode==6 && c>.999 && abs(x)<q[6] && abs(y)<q[7]){
   // Longitudinal ribs of the slotted crusher.
   if(abs(remainder(x,q[8]))<=q[9])depth=z;
  }else if(mode==7){
   double u=f[X]+local[0]-q[10];
   gap=min(gap,sqrt(max(0.,sq(.062)-sq(u)))-side*(f[Y]+local[1]-q[11]));
   if(c>.999 && z>=0 && z<=q[6] && abs(x)<=q[7] &&
      abs(remainder(x+.5*q[8],q[8]))<=q[9])depth=q[12]-side*y;
  }
  if(depth>0)count++;
  if(depth>edge){edge=depth;for(int j=0;j<3;j++)pos[j]=f[j]+local[j];}
 }
 q[38]=gap;
 if(edge<=0)return;
 double rel=sg*(d[VX+axis]-f[VX+axis]);
 double force=clamp((side?2450.:4200.)*edge+(side?5.:12.)*rel,0.,11.);
 if(force<=0)return;
 // Resolve permanent compression only against the opposing solid.
 bool backed=side?gap<.00015:f[Z]-f[LO]<=q[5]+.00015;
 double yield=side?.13:.62;
 double strain=mode==5 || !backed ? 0. : min({max(0.,force-yield)*dt*(side?9.:2.6),
       max(0.,q[45]-(side?.36:.24)),.77*edge/q[13]});
 q[45]-=strain;
 if(mode!=5)f[HI]=(f[LO]+q[14])*(side?pow(q[45],-.81):q[45])-f[LO];
 double tangent=d[VX]-f[VX],fr=clamp(2.0*tangent,-.24*force,.24*force);
 a[tool][axis]-=sg*force/d[M];a[cell][axis]+=sg*force/f[M];
 a[tool][X]-=fr/d[M];a[cell][X]+=fr/f[M];
 d[TOOLJ]+=force*dt;d[RUB]+=fr*tangent*dt;
 q[20]+=force*dt;q[21]+=force*max(strain*q[13],max(0.,rel)*dt)+fr*tangent*dt;
 q[22]+=dt;q[23]=max(q[23],edge);q[24]=max(q[24],double(count));
 q[25]+=fr*dt;q[25+axis]+=sg*force*dt;
 for(int j=0;j<3;j++)q[28+j]=pos[j];
 q[31]=max(q[31],force);q[32]+=force*strain*q[13];
}
inline void wall(Body *b,double *q){
 Body &f=b[int(q[2])];double sign=q[3];
 double excess=sign*f[VY]-q[38]/dt;
 if(excess>0){
  f[VY]-=sign*excess;q[33]+=excess*f[M];q[34]+=dt;
 }
}
