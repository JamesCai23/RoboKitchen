// Surface tracers in finite-volume cell coordinates. Each row refers to a
// local lot, never adds mass, and is rendered only over its own occupied cell.
#include <cstdint>
struct Marker { double x,y,angle,kind,id,cell; };
constexpr int limit=6144;
struct Tracers {
 double length,serial;
 Marker rows[limit];
 static double unit(uint32_t k){
  k^=k>>16; k*=0x7feb352d; k^=k>>15;k*=0x846ca68b;k^=k>>16;
  return (k+.5)/4294967296.;
 }
 void step(Cell *b,const int *active,int L,double dx,const double (*face)[2]){
  // Quotas resolve the exposed layer. A deeper column cannot expose more
  // than a monolayer of grains. Rare inclusions have fractional coverage.
  double want[K][11]={};int used[K][11]={},reserved[K][11]={};
  const double mm2=dx*dx*1e6;
  for(int j=0;j<L;j++){
   int i=active[j];auto a=b[i].a;double m=b[i].mass();
   if(m<1.e-6)continue;
   double hyd=sat(a[BOUND]/max(.0001,2.38*a[RICE]));
   double visibility=1-sat(1.6*a[RICE]/m);
   auto w=want[i];
   w[RICE]=min(a[RICE]/.026,mm2/(12.5+7.6*hyd)*sat(6.6*a[RICE]/m));
   w[ONION]=min(a[ONION]/.081,mm2/27.*sat(2.*a[ONION]/m))*visibility;
   w[GARLIC]=min(a[GARLIC]/.014,mm2/13.*sat(4.*a[GARLIC]/m))*visibility;
   w[TOM]=min(1.,a[TOM]/16.5);
   w[BASIL]=min(1.8,a[BASIL]*3.75);
   w[PEPPER]=min(3.,a[PEPPER]*540.);
   w[PARM]=min(9.,8.*a[PARM]*sat(1.-a[EMUL]/max(.0001,a[PARM]+a[MASC])));
   w[MASC]=min(1.,.64*a[MASC]*sat(1.-a[EMUL]/max(.0001,a[PARM]+a[MASC])));
  }
  auto quota=[&](int i,int k){return int(want[i][k]+unit(90347*i+60791*k+47));};
  // Linear reconstruction between signed face displacements. Direction
  // and distance include slope relaxation as well as spoon entrainment.
  int n=0,head[K],next[limit];fill(head,head+K,-1);
  auto append=[&](Marker r,int i,int k){
   r.cell=i;next[n]=head[i];head[i]=n;rows[n++]=r;used[i][k]++;
  };
  for(int t=0;t<int(length);t++){
   Marker r=rows[t];int i=r.cell,k=r.kind;
   double x=r.x-i%N+10.5,y=r.y-i/N+10.5;
   double l=i%N?face[i-1][0]:0,d=i>=N?face[i-N][1]:0;
   double u=l*(1-x)+face[i][0]*x,v=d*(1-y)+face[i][1]*y;
   double nx=r.x+u,ny=r.y+v;
   int ix=round(nx),iy=round(ny);
   if(ix*ix+iy*iy>100){nx=r.x;ny=r.y;ix=round(nx);iy=round(ny);}
   int to=(iy+10)*N+ix+10;
   if(want[to][k]<.008)continue;
   int cap=quota(to,k);
   // A drifting rare inclusion can still cover an adjacent cell's
   // fractional quota. Never create a second copy in that cell.
   if(k==TOM||k==BASIL||k==PEPPER){
    if(used[to][k]>=max(cap,1))continue;
    double dmin=2.26;int slot=-1;
    for(int a=max(-10,iy-1);a<=min(10,iy+1);a++)
     for(int h=max(-10,ix-1);h<=min(10,ix+1);h++){
      int q=(a+10)*N+h+10;
      double dd=(a-ny)*(a-ny)+(h-nx)*(h-nx);
      if(dd<dmin && reserved[q][k]<quota(q,k)){slot=q;dmin=dd;}
     }
    if(slot<0)continue;
    reserved[slot][k]++;cap=max(cap,1);
   }
   if(used[to][k]>=cap)continue;
   r.angle+=.5*((i%N<20?face[i+1][1]:0)-face[i][1]
               -(i+N<K?face[i+N][0]:0)+face[i][0]);
   r.x=nx;r.y=ny;append(r,to,k);
  }
  for(int t=0;t<L;t++){
   int i=active[t];int ix=i%N-10,iy=i/N-10;
   for(int k:{RICE,ONION,GARLIC,TOM,BASIL,PEPPER,PARM,MASC}){
    if(want[i][k]<.008)continue;
    int goal=quota(i,k)-reserved[i][k]+((k==TOM||k==BASIL||k==PEPPER)?used[i][k]:0);
    while(used[i][k]<goal && n<limit){
     // Choose a locally separated point among fixed candidates. Sparse
     // items retain a neighbourhood of their own as they drift.
     double spacing=(k==TOM?.021:k==BASIL?.012:k==MASC?.009:
                    k==RICE?.00325:k==ONION?.0038:.0012)/dx;
     double best=-1,bx=0,by=0;
     uint32_t seed=uint32_t(serial+1)*23497u+i*107u+13*k;
     for(int c=0;c<6;c++){
      double x=ix+unit(seed+2*c)-.5,y=iy+unit(seed+2*c+1)-.5;
      if(x*x+y*y>99.8)continue;
      double dist=spacing*spacing;
      int range=spacing>1.?2:1;
      for(int a=max(-10,iy-range);a<=min(10,iy+range);a++)
       for(int h=max(-10,ix-range);h<=min(10,ix+range);h++)
        for(int p=head[(a+10)*N+h+10];p>=0;p=next[p])if(rows[p].kind==k){
         double dx0=rows[p].x-x,dy0=rows[p].y-y;
         dist=min(dist,dx0*dx0+dy0*dy0);
        }
      if(dist>best){best=dist;bx=x;by=y;}
      if(best>=spacing*spacing)break;
     }
     if(best<.42*spacing*spacing)break;
     append({bx,by,6.283185307*unit(seed+13),double(k),++serial,double(i)},i,k);
    }
   }
  }
  length=n;
 }
};
