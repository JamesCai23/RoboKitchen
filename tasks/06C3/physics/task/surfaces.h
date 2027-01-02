// Static material coordinates and tissue detail are prepared once in surface.py.
// Variable deformation, exposure and coating use current particle state only.
struct Rest {
 double x,y,z,r,g,b,q,grain,stria,pores,tx,ty,tz;
};
struct Vertex {float x,y,z,r,g,b,t,i;};
static_assert(sizeof(Rest)==13*8 && sizeof(Vertex)==8*4);
extern "C" void deform(const P* particle, int id,const Rest* rest,int n,Vertex* out,
                       const B* bodies,const double* defl,double lift){
 const P &p=particle[id];
 int j=p.b,k=p.kind;
 double ca=cos(p.a),sa=sin(p.a),ct=cos(p.turn),st=sin(p.turn);
 if(k==1 && p.bond){ca=1;sa=0;}
 const double glaze=min(1.,p.coat/max(.01,p.raw*.04));
 const double done[4][3]={{.172,.061,.027},{.244,.119,.057},{.42,.173,.103},{.75,.104,.009}};
 const double sauce[3]={.191,.039,.007},mash[3]={.912,.733,.387},herb[3]={.14,.063,.015};
 double zmin=0;
 for(int h=0;h<n;h++){
  const Rest&a=rest[h]; Vertex&b=out[h];
  double x=a.x,y=a.y,z=a.z,u=x,v=y,w=z,albedo[3]={a.r,a.g,a.b};
  if(k==4||k==5){
   u*= (1+p.damage*a.tx)*(1+.12*p.damage);
   v*= (1+p.damage*a.ty)*(1+.12*p.damage);
   w*= (1+p.damage*a.tz)*(1-.09*p.damage);
   for(int m=0;m<3;m++)albedo[m]+=(mash[m]-albedo[m])*.48*p.damage;
  }else if(k<=3){
   if(!k){v=y*ct-z*st;w=y*st+z*ct;if(j!=-2&&p.turn>1.5707963267948966)z=-z;}
   if(k==1&&!p.bond){u=a.tx;v=a.ty;w=a.tz;}
   double brown=sat(p.brown*(1-z)*.57+p.other*(1+z)*.57+p.soft*.23+.10*a.q);
   double ink=clamp(p.soft*.62+brown*.95,0.,.96);
   double coat=clamp(.14*p.wet+glaze*(.46+.24*a.q-.17*((!k&&j!=-2&&p.turn>1.5707963267948966)?a.tx:a.grain)+.12*(1-z)),0.,.89);
   if(k==1)coat*=.63;
   if(k==3)coat*=.45;
   for(int m=0;m<3;m++){
    double &c=albedo[m],raw=c;
    c+=(done[k][m]*(.96+.37*a.q)-c)*ink;
    if(!k)c*=((j!=-2&&p.turn>1.5707963267948966)?a.ty:a.stria);
    c+=(sauce[m]*(.94+.47*a.q)-c)*coat;
    if(k==1)c*=a.pores;
    if(k==2)c*=clamp(.76+.51*raw,.71,1.22);
   }
   if(!k){double f=1+.024*coat;u*=f;v*=f;w*=f;}
   w*=1-.073*brown;
   if(k==2){u+=p.soft*(.24*z+.147*a.stria);v*=1+.12*p.soft;}
  }else if(k>=7)for(int m=0;m<3;m++)albedo[m]+=(herb[m]-albedo[m])*.65*p.soft;
  double grad=sat(.5+.5*z);
  b.x=(ca*u-sa*v)*p.r; b.y=(sa*u+ca*v)*p.r; b.z=w*p.r;
  zmin=min(zmin,w);
  b.r=albedo[0];b.g=albedo[1];b.b=albedo[2];
  b.t=p.base*(1-grad)+p.skin*grad;b.i=1000+id;
 }
 const double scale=(p.bond||(!k&&j==-2))?1.:1./max(.25,-zmin);
 const B base=j<0?B{}:bodies[j];
 double cs=cos(base.theta),sn=sin(base.theta);
 double dz=j>=0&&j<6?defl[j]:0;
 for(int i=0;i<n;i++){
  auto &v=out[i];
  double x=v.x+p.x,z=(v.z*scale+p.z)*(1.-p.film)+(j==1?lift:0);
  v.x=base.x+cs*x+sn*z;v.y+=base.y+p.y;
  v.z=base.z+dz+cs*z-sn*x;
 }
}
// Maximum meniscus height around each surface intersection. Only evaluate
// the exponential at the closest interface, preserving the radial profile.
extern "C" void ridge(const P* p,int n,double level,const double* x,const double*y,double* out,int count){
 for(int i=0;i<count;i++)out[i]=1.;
 for(int k=0;k<n;k++){
  auto &a=p[k];if(a.b!=0||abs(a.z-level)>a.r+.004)continue;
  double rad=sqrt(max(.000001,sq(a.r)-sq(a.z-level)));
  for(int i=0;i<count;i++)out[i]=min(out[i],abs(sqrt(sq(x[i]-a.x)+sq(y[i]-a.y))-rad));
 }
 for(int i=0;i<count;i++)out[i]=exp(-out[i]/.0025);
}
extern "C" void buffers(const Vertex* v,int n,float* points,float* colors,float* bounds){
 float lo[3]={100,100,100},hi[3]={-100,-100,-100};
 for(int i=0;i<n;i++){
  const float* a=(const float*)(v+i);
  for(int j=0;j<3;j++){
   lo[j]=min(lo[j],a[j]);hi[j]=max(hi[j],a[j]);
   points[3*i+j]=a[j];colors[3*i+j]=clamp(a[j+3],.0008f,1.f);
  }
 }
 for(int j=0;j<3;j++){bounds[j]=lo[j];bounds[j+3]=hi[j];}
}
extern "C" void rays(const Vertex*v,int n,const double* eye,const double* m,double f,float* q){
 for(int i=0;i<n;i++,q+=5){
  double x=v[i].x-eye[0],y=v[i].y-eye[1],z=v[i].z-eye[2];
  double d=x*m[6]+y*m[7]+z*m[8];q[2]=d;
  double scale=.25*f/max(.001,d);
  q[0]=(x*m[0]+y*m[1]+z*m[2])*scale+143.375;
  q[1]=-(x*m[3]+y*m[4]+z*m[5])*scale+80.375;
  q[3]=v[i].t;q[4]=v[i].i;
 }
}
#include <cstdint>
struct Command{const Rest* rest;Vertex* out;int64_t id,count;};
extern "C" void deform_many(const P*p,const B* b,const double*dz,double lift,const Command*batch,int n) {
 for(int i=0;i<n;i++)deform(p,batch[i].id,batch[i].rest,batch[i].count,batch[i].out,b,dz,lift);
}

// Each droplet keeps its own mass, temperature, position and material ID.
// A change in count only affects the separate stream, never the pan topology.
extern "C" void droplets(const double* drops,int count,const double* sphere,int n,Vertex* out){
 const double col[][3]={{.49,.241,.021},{.42,.004,.001},{.66,.33,.042},{.028,.020,.019},{.25,.051,.008}};
 for(int j=0;j<count;++j,drops+=9){
  const double* m=drops+3;
  int id=0;
  double mass=0.;
  for(int k=0;k<5;++k){mass+=m[k]; if(m[k]>m[id])id=k;}
  double r=pow(mass*1.e-6/(4.*M_PI/3.),1./3.);
  const double* c=col[m[2]>0?2:m[1]>0?1:m[4]>0?4:m[3]>0?3:0];
  for(int i=0;i<n;++i,++out){
   out->x=drops[0]+sphere[3*i]*(.7*r);
   out->y=drops[1]+sphere[3*i+1]*(.7*r);
   out->z=drops[2]+sphere[3*i+2]*(1.95*r);
   out->r=c[0];out->g=c[1];out->b=c[2];out->t=drops[8];out->i=400+id;
  }
 }
}
