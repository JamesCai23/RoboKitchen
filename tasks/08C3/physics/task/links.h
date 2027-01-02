// Auxiliary tool state is shared with solver.py. All measurements in SI.
// mode, tool, cell, ... inputs [0..19], per-step integrals [20..39],
// persistent spill/force data from the most recent substep [40..59].
inline double scoopBottom(double r){
 double c=cos(r),s=abs(sin(r));
 double y=c<=0?1.:min(1.,.024*s/(.046*c));
 return .024*s*y-.023*c*y*y;
}
inline void scoop(Body &d, double *q, double *a) {
 // Wetted inlet along the low arc of the paraboloid. Inflow is limited
 // by the head at each point plus the velocity sweeping into the pool.
 double c=cos(d[R]),s=sin(d[R]),cy=cos(d[H]),sy=sin(d[H]);
 double h=q[5]+q[6],area=0,flux=0,pressure=0,wet=0,deep=0;
 double u=d[VX]*sy-d[VY]*cy+d[VR]*(.023*c-.024*s);
 double w=d[VZ]-d[VR]*(.024*c+.023*s);
 for(int k=0;k<48;k++){
  double x=.035*(2*(k+.5)/48.-1),y=-.024*sqrt(1-sq(x/.035));
  double px=d[X]+cy*x-sy*(y*c-.023*s)-q[3],py=d[Y]+sy*x+cy*(y*c-.023*s)-q[4];
  if(sq(px)+sq(py)>sq(q[7]))continue;
  double z=d[Z]+y*s+.023*c;
  double depth=h-max(z,q[5]);if(depth<=0 || z<q[5]-.00025)continue;
  double da=.070/48*depth;
  wet+=.070/48;area+=da;deep=max(deep,depth);
  pressure+=.5*q[8]*g*depth*da;
  flux+=da*(.62*sqrt(2*g*depth)+max(0.,u*s-w*c));
 }
 double resistance=min(1.6,area*(q[9]*hypot(u,w)/.003+.5*q[8]*(sq(u)+sq(w))));
 double drag=pressure+resistance,vy=u/(.0001+hypot(u,w)),vz=w/(.0001+hypot(u,w));
 double force[3]={-sy*resistance*vy,cy*resistance*vy,pressure-resistance*vz};
 for(int j=0;j<3;j++){a[j]+=force[j]/d[M];q[25+j]+=force[j]*dt;}
 q[20]+=drag*dt;q[21]+=resistance*hypot(u,w)*dt;
 double z=d[Z]-.024*s+.023*c;
 if(z>h)q[10]=1;
 if(q[10] && d[R]>.40 && d[R]<1.36 && drag>0 && z<h && z>=q[5]-.00025){
  // A finite pool loses mass as the edge sweeps in. Retain a small
  // draining heel, and limit liquid pickup by the tool's metered dose.
  double m=min({q[11],q[12],q[8]*flux*dt});
  if(m>0){
   for(int j=0;j<3;j++)d[VX+j]*=d[M]/(d[M]+m);
   d[M]+=m;q[11]-=m;q[12]-=m;q[22]+=m;
   q[23]=max(q[23],deep);q[24]=max(q[24],wet);
   q[28]=z;q[29]=h;q[30]=d[R];q[31]=drag;
   q[32]=d[X]+sy*(.024*c+.023*s);q[33]=d[Y]-cy*(.024*c+.023*s);
   double ratio=max(0.,q[12]/q[13]);
   q[7]=q[14]*min(1.,cbrt(ratio));
   q[6]=q[12]/(q[8]*M_PI*max(1.e-14,sq(q[7])));
  }
 }
}
inline void clampBreast(Body *b,double *q,double (*sum)[6]){
 int tool=q[1],i=q[2],root=b[i][WELD];
 Body &d=b[tool],&f=b[i];
 double *s=sum[root],*t=sum[tool],m=s[5],mt=t[5];
 double dy=d[Y]-f[Y],dz=d[Z]-f[Z],c=cos(f[R]),sn=sin(f[R]);
 double ey=dy*c+dz*sn,ez=dz*c-dy*sn,dr=d[R]-f[R];
 double L=ey+q[5]*cos(dr)-q[3],Rr=q[4]-(ey+q[6]*cos(dr));
 q[40]=L;q[41]=Rr;q[42]=dr;
 if(abs(d[X]-f[X])>.008 || abs(ez)>.007 || abs(dr)>.10 || abs(d[H]-f[H])>.04)return;
 double nl=clamp(4100*L,0.,9.),nr=clamp(4100*Rr,0.,9.);
 q[43]=nl;q[44]=nr;
 if(min(nl,nr)<=0)return;
 // Opposed compliant jaws. Solve the tangential no-slip constraint
 // with a shared Coulomb bound on translation and torque.
 double J[4],norm=0,rad=.5*(q[4]-q[3]);
 for(int j=0;j<4;j++){
  double va=t[j]/mt,vb=s[j]/m;
  J[j]=(va-vb+42*(d[j]-f[j]))/(1./mt+1./m);
  norm+=sq(J[j]*(j==3?rad:1.));
 }
 double alpha=min(1.,.64*2*min(nl,nr)*dt/sqrt(norm+1.e-30));
 double work=0;
 for(int j=0;j<4;j++){
  double imp=J[j]*alpha;
  t[j]-=imp;s[j]+=imp;double impulse=imp*(j==3?sq(rad)/3:1.);
  q[25+j]+=impulse;work+=impulse*s[j]/m;
 }
 q[20]+=(nl+nr)*dt;q[21]+=work;q[22]+=dt;q[23]+=nl*dt;q[24]+=nr*dt;
 d[TOOLJ]+=(nl+nr)*dt;
}
