#include <mujoco/mjdata.h>
#include <cmath>
#include <algorithm>
// Aggregate all constraint impulses. For the elliptic cone the first three
// constraint directions are exactly the normal and two friction axes.
extern "C" void collect(const mjData* d, int* ids, double* pairs,int k,int pad, double *load){
 for(int j=0;j<d->ncon;++j){
  const mjContact &c=d->contact[j];
  if(c.efc_address<0) continue;
  int a=c.geom[0],b=c.geom[1];
  const double *f=d->efc_force+c.efc_address;
  int i=ids[a],l=ids[b];
  double* r=pairs+12*(64*std::min(i,l)+std::max(i,l));
  if(!r[0])r[10]=k;
  r[0]+=f[0]*.002; r[1]+=std::hypot(f[1],f[2])*.002;
  r[3]=std::min(r[3],c.dist); r[11]=k;
  if(r[2]<f[0]){
    r[2]=f[0];for(int t=0;t<3;t++){r[4+t]=c.pos[t];r[7+t]=c.frame[t];}
  }
  int p=a==pad||a==pad+1?a:b;
  if(p==pad||p==pad+1) load[p-pad]+=(a==p?1:-1)*(f[0]*c.frame[2]+f[1]*c.frame[5]+f[2]*c.frame[8]);
 }
}

#include <mujoco/mujoco.h>
// Same compliant centre-of-mass tool and food actuators used in Host.advance.
// Each 50 ms command includes exactly 25 force and contact evaluations.
// Cutting and interactive callbacks stay on the individual substep path.
static void cap(double* p,double maxNorm) {
 const double scale=std::min(1.,maxNorm/(1e-15+mju_norm3(p)));
 mju_scl3(p,p,scale);
}
extern "C" void servos(const mjModel *m,mjData *d,int count,const int *body,
                       const double *target,double *measurements) {
  for (int a=0;a<count;++a) {
   int i=body[a*2];
   bool blade=body[a*2+1];
   const double *g=target+a*18;
   const double *matrix=g+9,*vel=d->cvel+6*i,*p=d->xipos+i*3,*J=d->ximat+i*9;
   const double mass=m->body_mass[i],w=blade?178.:150.,wr=blade?198.:173.;
   double *rec=measurements+a*10;
   double *f=rec+3,*tau=rec+6;
   double deviation[9],quat[4],angular[3],local[3];
   mju_mulMatMatT(deviation,matrix,d->xmat+9*i,3,3,3);
   mju_mat2Quat(quat,deviation);
   mju_quat2Vel(angular,quat,1.);
   for (int j=0;j<3;++j) {
    rec[j]=p[j];
    f[j]=mass*((g[j]-p[j])*(w*w)+(g[j+3]-vel[j+3])*(1.78*w)+(j==2?9.81:0.));
    angular[j]=angular[j]*(wr*wr)+(g[j+6]-vel[j])*wr*1.75;
   }
   cap(f,blade?32.:220.*mass);
   mju_mulMatTVec3(local,J,angular);
   for(int j=0;j<3;++j)local[j]*=m->body_inertia[3*i+j];
   mju_mulMatVec3(tau,J,local);
   cap(tau,blade?2.1:.36);
   mju_addTo(d->xfrc_applied+6*i,f,6);
   rec[9]=m->opt.timestep*(mju_dot3(f,vel+3)+mju_dot3(tau,vel));
  }
}

extern "C" int interval(const mjModel *m,mjData *d,int* ids,double* pairs,int pad,
                        double* load,int count,const int* body,const double* target,double* measurements) {
 for (int k=0;k<25;++k) {
  mju_zero(d->xfrc_applied,6*m->nbody);
  servos(m,d,count,body,target+k*count*18,measurements+k*count*10);
  mj_step(m,d);
  for(int j=0;j<m->nq;++j)if(mju_isBad(d->qpos[j]))return k;
  collect(d,ids,pairs,k,pad,load);
 }
 return 25;
}

// Blade coordinates of each quadrature point in the fresh area swept by the edge.
// The output is used both for geometric rejection and the force/work calculation.
extern "C" void section(const double *samples,int n,const double* R,const double *t,double* out) {
 double umin=1e6,umax=-1e6,zmin=1e6,zmax=-1e6,offset=0,force=0,weight=0,moment=0;
 for(int j=0;j<n;j++,samples+=5){
   const double u=mju_dot3(samples,R)+t[0],v=mju_dot3(samples,R+3)+t[1],z=mju_dot3(samples,R+6)+t[2];
   zmin=std::min(zmin,z);zmax=std::max(zmax,z);
   umin=std::min(umin,u);umax=std::max(umax,u);offset=std::max(offset,std::abs(v));
   const double w=std::max(0.,1.-std::abs(z)/1.1)*samples[3];
   force+=w*samples[4];moment+=u*(w+1e-9);weight+=w+1e-9;
 }
 out[0]=umin;out[1]=umax;out[2]=zmin;out[3]=zmax;out[4]=offset;out[5]=force/1100.;out[6]=moment/weight;
}

// Finite flat scale insert. A fully supported mesh against a flat floor has
// exact signed distances from its hull vertices to the top face. This avoids
// repeated GJK/EPA clipping against four irrelevant sides of the insert.
// Outside this domain use MuJoCo's full box-mesh contact routine.
static mjfCollision ordinaryBoxMesh;
static int trayContacts(const mjModel *m,mjData *d,mjContact *con,int a,int b,mjtNum margin){
 auto fallback=[&](){return ordinaryBoxMesh(m,d,con,a,b,margin);};
 if(m->nuser_geom!=1||m->geom_user[a]!=10122026.0||m->geom_contype[b]!=1)return fallback();
 const double *A=d->geom_xmat+9*a,*B=d->geom_xmat+9*b,*center=d->geom_xpos+3*b;
 const double *s=m->geom_size+3*a;
 double R[9],delta[3],o[3];
 mju_mulMatTMat(R,A,B,3,3,3);
 mju_sub3(delta,center,d->geom_xpos+3*a);
 mju_mulMatTVec3(o,A,delta);
 if(o[2]<=s[2])return fallback();
 // Test the oriented mesh bounds. A hull at a rim needs the general solver.
 const double *bounds=m->geom_aabb+6*b;
 for(int l=0;l<2;l++){
    double half=0;
    for(int k=0;k<3;k++)half+=std::abs(R[l*3+k])*bounds[k+3];
    if(std::abs(o[l]+mju_dot3(R+3*l,bounds))+half+margin>s[l])return fallback();
 }
 const int id=m->geom_dataid[b],nv=m->mesh_vertnum[id];
 const float *verts=m->mesh_vert+3*m->mesh_vertadr[id];
 const double z=o[2]-s[2];
 // Four well-spaced vertices on the true contact patch, starting from
 // maximum indentation. Reduce by farthest point in the tangent plane.
 struct Sample {double x,y,d,r;int j;};
 Sample pts[1024];
 int n=0,k=0;
 for(int j=0;j<nv;j++){
    const float *v=verts+3*j;
    double gap=z+R[6]*v[0]+R[7]*v[1]+R[8]*v[2];
    if(gap>margin)continue;
    if(n==1024||gap<-.001)return fallback();
    pts[n]={R[0]*v[0]+R[1]*v[1]+R[2]*v[2],R[3]*v[0]+R[4]*v[1]+R[5]*v[2],gap,1.,j};
    if(gap<pts[k].d) k=n;
    ++n;
 }
 if(!n)return 0;
 double normal[3]={A[2],A[5],A[8]};
 int count=0;
 for(;;){
    auto &v=pts[k];
    auto &c=con[count++];
    c.dist=v.d;
    mju_copy3(c.frame,normal);
    mju_zero3(c.frame+3);
    double local[3];for(int i=0;i<3;i++)local[i]=verts[3*v.j+i];
    mju_mulMatVec3(c.pos,B,local);
    for(int i=0;i<3;i++)c.pos[i]+=center[i]-.5*v.d*normal[i];
    if(count>=4 || count==n)break;
    double far=0;
    for(int j=0;j<n;j++){
       double x=pts[j].x-v.x,y=pts[j].y-v.y;
       pts[j].r=std::min(pts[j].r,x*x+y*y);
       if(pts[j].r>far){far=pts[j].r;k=j;}
    }
    if(far<1e-14)break;
 }
 return count;
}
extern "C" void useTrays(){
 auto &dispatch=mjCOLLISIONFUNC[mjGEOM_BOX][mjGEOM_MESH];
 if(dispatch==trayContacts)return;
 ordinaryBoxMesh=dispatch;dispatch=trayContacts;
}
