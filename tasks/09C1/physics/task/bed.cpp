// Cell-centred conservative shallow bed. All advected fields extensive, g, J, m, s.
#include <cmath>
#include <algorithm>
#include <cstring>
using namespace std;
enum {OIL,ONION,SALT,GARLIC,RICE,TOM,STOCK,PARM,MASC,BASIL,PEPPER,
      BOUND,CENTRE,COAT,GEL,STARCH,EMUL,SOFT,SPLIT,ENERGY,CORE,FRY,GFRY,COUNT};
constexpr int N=21,K=N*N;
constexpr double cp[]={2,3.7,.9,3.4,1.55,3.92,4.18,2.5,3.1,3.7,1};
double sat(double v){return clamp(v,0.,1.);}
struct Cell{
 double a[COUNT];
 double mass() const{double v=0;for(int i=0;i<11;i++)v+=a[i];return v;}
 double capacity()const{double v=0;for(int i=0;i<11;i++)v+=a[i]*cp[i];return v;}
 double temperature()const{return capacity()<1e-10?22:a[ENERGY]/capacity();}
 double mobile()const{return max(0.,a[STOCK]+.39*a[TOM]+.31*a[SPLIT]-a[BOUND]);}
 double volume()const{return mass()+a[OIL]*.09+a[RICE]*.24-.12*a[BOUND]+a[BASIL]*1.2;}
 void move(Cell& b,double f){
  for(int i=0;i<COUNT;i++){double z=a[i]*f;a[i]-=z;b.a[i]+=z;}
 }
};
#include "markers.hpp"
// Gravity current on the sloping inner dish. Face transfers are evaluated
// from the same substep state. Every gram carries all of its extensive
// fields, including energy, dissolved starch, tomato cores and bound water.
static void settle(Cell *b, double *aux, const int *active, int L, double dx,
                   double h, Tracers *skin){
 const double scale=1.e-6/(dx*dx);
 double floor[K]={},depth[K]={},flow[K][2]={};
 int links[K][2]={};
 for(int j=0;j<L;j++){
  int i=active[j],x=i%N-10,y=i/N-10;
  double r=hypot(x,y)*dx;
  floor[i]=r<=.087?0:r<=.095?.375*(r-.087):.003+(.009/.011)*(r-.095);
  links[i][0]=(x+1)*(x+1)+y*y<=100?i+1:-1;
  links[i][1]=x*x+(y+1)*(y+1)<=100?i+N:-1;
 }
 constexpr int sub=16;
 for(int it=0;it<sub;it++){
  Cell delta[K]={};
  for(int j=0;j<L;j++){
   int i=active[j];depth[i]=b[i].volume()*scale;
  }
  bool moving=false;
  for(int j=0;j<L;j++){
   int i=active[j];
   for(int axis=0;axis<2;axis++){
    int k=links[i][axis];if(k<0)continue;
    double d=depth[i]+floor[i]-depth[k]-floor[k];
    int src=d>=0?i:k, dst=d>=0?k:i;
    double z=depth[src];
    if(z<1.e-8)continue;
    // Bingham yield ~5 Pa. Bound the wave speed and the amount that
    // can flatten across a face so neither high slopes nor dry neighbours
    // can overdraw a column. The 4 outgoing fractions sum to <= 0.8.
    double drive=abs(d)-dx*min(.17,5./(9800.*z));
    if(drive<=1.e-8)continue;
    double c=sqrt(9.81*z);
    double f=min(.20*min(1.,drive/z), h/sub*c/dx*min(1.,1.8*drive/dx));
    for(int m=0;m<COUNT;m++){
     double q=b[src].a[m]*f;
     delta[src].a[m]-=q;delta[dst].a[m]+=q;
    }
    flow[i][axis]+=d>=0?f:-f;moving=true;
   }
  }
  if(!moving)break;
  for(int j=0;j<L;j++){
   int i=active[j];
   for(int m=0;m<COUNT;m++)b[i].a[m]+=delta[i].a[m];
  }
 }
 skin->step(b,active,L,dx,flow);
 for(int j=0;j<L;j++){
  int i=active[j];double *d=aux+6*i;
  d[0]=b[i].volume()*scale;d[1]=9800*d[0];
  d[2]=flow[i][0]*dx/h;d[3]=flow[i][1]*dx/h;
  d[4]=b[i].temperature();d[5]=b[i].mobile();
 }
}
// Native meshes sample depth, pressure, effective velocity and thermal flux of these same cells.
extern "C" void evolve(Cell *b,double *aux,double *p,double *vap,int pan,double dx,
                       double tx,double ty,double vx,double vy,double shear,
                       double watts,double target,double h,Tracers *skin){
 double face[K][2]={};
 double area=dx*dx,metal=p[0],heat=0,mass=0,cap=0,hot=0,steam=0;
 double rad[N*N],height[K],U[K],V[K],contact[K],surface=0;
 int active[K],L=0;
 for(int i=0;i<K;i++){
  int x=i%N-10,y=i/N-10;
  if(x*x+y*y>100)continue;
  active[L++]=i;
  rad[i]=sqrt(x*x+y*y)*.1;
  mass+=b[i].mass();
  cap+=b[i].capacity();
  if(b[i].mass()>1e-5)surface+=min(1.,b[i].mass()/.28);
 }
 double power=pan?clamp((target-metal)*120.,0.,watts):0;
 for(int j=0;j<L;j++){
  int i=active[j];Cell &c=b[i];double *a=c.a;
  double x=(i%N-10)*dx,y=(i/N-10)*dx,r=rad[i],m=c.mass();
  double w=exp(-((tx-x)*(tx-x)+(ty-y)*(ty-y))/.0015);
  double local=shear*w, speed=sqrt(vx*vx+vy*vy);
  // Viscous coupling to the passing tool and entrained azimuthal circulation.
  double spin=(tx*vy-ty*vx)*22*shear;
  U[i]=.41*local*vx-y*spin;
  V[i]=.41*local*vy+x*spin;
  contact[i]=w*shear*speed;
  if(m>1e-9){
   double C=c.capacity(),T=c.temperature();
   double dQ=(metal-T)*min(C*.21,h*(pan?105.:22.)*(1.12-.32*r*r)*min(1.,m/.22)/max(55.,surface));
   heat+=dQ;
   double loss=(T-22)*min(C*.03,h*.0033*min(1.,m/.22));
   a[ENERGY]+=dQ-loss;
   T=c.temperature();
   double wet=c.mobile();
   double excess=max(0.,(T-99.65)*C);
   // Accessible free water. Evaporating water carries sensible and latent heat.
   if(excess>0){
    int src=(a[STOCK]>1e-6&&wet>1e-6)?STOCK:(wet>1e-6?TOM:ONION);
    double avail=src==ONION?max(0.,a[ONION]-.60*a[SALT]*220):min(wet,a[src]*(src==TOM?.48:1.));
    if(src==ONION && (a[RICE]>.001||a[FRY]>.92*a[ONION]))avail=0;
    double dm=min(avail,excess/2256.);
    if(dm>0){
     double f=1-dm/a[src];
     if(src==TOM){a[SOFT]*=f;a[SPLIT]*=f;a[CORE]*=f;}
     if(src==ONION)a[FRY]*=f;
     a[src]-=dm;vap[src]+=dm;steam+=dm;
     a[ENERGY]-=dm*(2256.+cp[src]*99.65);
    }
   }
   T=c.temperature();
   double cook=sat((T-67)/30),warm=sat((T-52)/35),oil=sat(15*a[OIL]/m);
   a[FRY]+=(a[ONION]-a[FRY])*h*warm*(.4+.6*oil)/187;
   a[GFRY]+=(a[GARLIC]-a[GFRY])*h*warm*(.4+.6*oil)/19;
   a[COAT]+=(a[RICE]-a[COAT])*h*oil*warm*(.048+.95*contact[i]);
   if(a[TOM]>0){
    double dt=(T*a[TOM]-a[CORE])*h/36.;
    a[CORE]+=dt;
    a[ENERGY]-=.32*dt*cp[TOM];
    double inside=sat((a[CORE]/a[TOM]-62)/33);
    a[SOFT]+=(a[TOM]-a[SOFT])*inside*h/165.;
    a[SPLIT]+=(a[SOFT]-a[SPLIT])*h*(.004*inside+.29*contact[i]);
   }
   double R=a[RICE],water=c.mobile();
   if(R>1e-10){
    double hydration=sat(water/(R*.65));
    double uptake=min(water,h*max(0.,2.38*R-a[BOUND])*cook*hydration/635.);
    a[BOUND]+=uptake;
    a[CENTRE]+=(R*sat(a[BOUND]/(R*1.68))-a[CENTRE])*cook*h/925.;
    a[GEL]+=(R-a[GEL])*h*cook*sat(a[BOUND]/R)/240.;
    a[STARCH]+=max(0.,.085*a[GEL]-a[STARCH])*h*(.00035+.148*contact[i])*warm;
   }
   a[EMUL]+=max(0.,a[PARM]+a[MASC]-a[EMUL])*h*warm*sat(70*a[STARCH]/m)*(.013+18*contact[i]);
   hot+=a[ENERGY];
  }
  height[i]=c.volume()*1e-6/area;
  aux[6*i]=height[i];aux[6*i+1]=9800*height[i];aux[6*i+2]=U[i];aux[6*i+3]=V[i];
  aux[6*i+4]=c.temperature();aux[6*i+5]=c.mobile();
 }
 p[0]+=(power*h-heat-(metal-22)*(pan?1.75:.62)*h)/(pan?805.:410.);
 p[1]+=power*h;p[2]+=heat;p[3]=steam/h;p[4]=hot/max(cap,1e-9);
 if(!pan){settle(b,aux,active,L,dx,h,skin);return;}
 // Original pan fluxes.
 for(int j=0;j<L;j++){
  int i=active[j];
  for(int axis=0;axis<2;axis++){
   int k=i+(axis?N:1);
   if(k>=K || (!axis&&i%N==20))continue;
   int x=k%N-10,y=k/N-10;if(x*x+y*y>100)continue;
   double d=height[i]-height[k],u=axis?(V[i]+V[k])*.5:(U[i]+U[k])*.5;
   double yield=.00004;
   double slope=copysign(max(0.,abs(d)-yield),d);
   double f=clamp(h*u/dx,-.21,.21)+clamp(4.65*h*slope/max(.0002,max(height[i],height[k])),-.19,.19);
   face[i][axis]=f;
   if(f>0)b[i].move(b[k],f);else b[k].move(b[i],-f);
  }
 }
 skin->step(b,active,L,dx,face);
 // Camera and contact probes both sample the transported inventory.
 for(int j=0;j<L;j++){
  int i=active[j];
  aux[6*i+4]=b[i].temperature();
  aux[6*i+5]=b[i].mobile();
 }
}
// Perspective-correct raster at centres of pixels (4x+2,4y+2) on RTX depth plane.
// Final association is rejected unless native distance_to_image_plane agrees.
extern "C" __attribute__((target("sse4.1"))) void raster(int count,const float *p,const int *f,const float *tc,const int *id,
                       float *depth,float *temp,int *part){
 for(int t=0;t<count;t++){
  int i=f[3*t],j=f[3*t+1],k=f[3*t+2];
  auto a=p+3*i,b=p+3*j,c=p+3*k;
  if(min({a[2],b[2],c[2]})<.01)continue;
  int l=max(0,(int)ceil(min({a[0],b[0],c[0]}))),r=min(287,(int)floor(max({a[0],b[0],c[0]})));
  int m=max(0,(int)ceil(min({a[1],b[1],c[1]}))),n=min(161,(int)floor(max({a[1],b[1],c[1]})));
  if(l>r||m>n)continue;
  float det=(b[1]-c[1])*(a[0]-c[0])+(c[0]-b[0])*(a[1]-c[1]);
  if(abs(det)<1e-10)continue;
  for(int y=m;y<=n;y++)for(int x=l;x<=r;x++){
   float q=((b[1]-c[1])*(x-c[0])+(c[0]-b[0])*(y-c[1]))/det;
   float u=((c[1]-a[1])*(x-c[0])+(a[0]-c[0])*(y-c[1]))/det;
   float v=1-q-u;
   if(q<0||u<0||v<0)continue;
   int h=y*288+x; q/=a[2];u/=b[2];v/=c[2];float z=1/(q+u+v);
   if(z<depth[h]){depth[h]=z;temp[h]=(q*tc[i]+u*tc[j]+v*tc[k])*z;part[h]=id[i];}
  }
 }
}
// Area weighted geometric normals with the same topology as the thermal pass.
extern "C" void normals(int n,int l,const float* p,const int* f,float* out){
 for(int t=0;t<l;t++){
  int i=3*f[3*t],j=3*f[3*t+1],k=3*f[3*t+2];
  for(int h=0;h<3;h++){
   int u=(h+1)%3,v=(h+2)%3;
   float w=(p[j+u]-p[i+u])*(p[k+v]-p[i+v])-(p[j+v]-p[i+v])*(p[k+u]-p[i+u]);
   out[i+h]+=w;out[j+h]+=w;out[k+h]+=w;
  }
 }
 for(int i=0;i<3*n;i+=3){
  float q=sqrt(out[i]*out[i]+out[i+1]*out[i+1]+out[i+2]*out[i+2]);
  if(q>1e-15){out[i]/=q;out[i+1]/=q;out[i+2]/=q;}else out[i+2]=1.f;
 }
}

// One original 1/240 s transport step, in emission order. Deposit into
// the bed in Python, where the conserved inventory and scale impulses live.
extern "C" double advect(double **rows, int n, double dt, const double *support,
                         const double *field, const double *width, const double *floor_z,
                         double cohesion, int *hits){
 if(n>1 && rows[n-1][6]>=0){
  for(int k=1;k<n;++k){
   double *x=rows[k-1], *y=rows[k];
   if(x[6]<0 || y[6]!=x[6]+1)continue;
   const double m=x[7], w=y[7];
   const double gel=sat((x[8]+y[8]+2*(x[9]+y[9]))/(.088*(m+w)));
   const double dx=y[0]-x[0],dy=y[1]-x[1],dz=y[2]-x[2];
   const double scale=dt*gel*sat(1.-(dx*dx+dy*dy+dz*dz)/(.014*.014));
   double sq=0;
   for(int i=0;i<2;i++){
    const double dv=scale*(1550*(y[i]-x[i])+54*(y[3+i]-x[3+i]));
    x[3+i]+=dv*(w/(m+w));y[3+i]-=dv*(m/(m+w));sq+=dv*dv;
   }
   cohesion+=.001*m*w/(m+w)*sqrt(sq);
  }
 }
 int live=0,events=0;
 for(int k=0;k<n;k++){
  double *p=rows[k];
  p[5]-=9.81*dt;
  for(int i=0;i<3;i++)p[i]+=dt*p[i+3];
  int target=-1;
  for(int j=0;j<3;j++){
   double dx=p[0]-support[j*3],dy=p[1]-support[j*3+1],r=j?width[j]*10.:.122;
   if(dx*dx+dy*dy>r*r)continue;
   int cell=220+int(nearbyint(dx/width[j]))+21*int(nearbyint(dy/width[j]));
   if(p[2]<=support[j*3+2]+floor_z[j]+field[6*(j*K+cell)]+.0005){
    target=j;break;
   }
  }
  if(target==-1 && p[2]>0) rows[live++]=p;
  else hits[++events]=4*k+target+1;
 }
 hits[0]=events;
 return cohesion;
}

// Inspect only vertices of faces which are actually present in each bowl.
extern "C" void food_height(int count,const float* p,const int* faces,const int* part,float* top){
 for(int t=0;t<count;t++,faces+=3){
  int label=part[faces[0]];
  if(label<70 || label>=90)continue;
  auto& z=top[label/10-7];
  for(int k=0;k<3;k++)z=max(z,p[3*faces[k]+2]);
 }
}

// Retain the pairwise order of the contiguous float64 sums in the model.
static double pair_sum(const double *v,int n){
 if(n<8){
  double a=-0.;
  for(int i=0;i<n;i++)a+=v[i];
  return a;
 }
 if(n>128){
  int m=n/2/8*8;
  return pair_sum(v,m)+pair_sum(v+m,n-m);
 }
 double r[8];
 copy_n(v,8,r);
 int j=8;
 for(;j+7<n;j+=8)for(int k=0;k<8;++k)r[k]+=v[j+k];
 double sum=((r[0]+r[1])+(r[2]+r[3]))+((r[4]+r[5])+(r[6]+r[7]));
 for(;j<n;j++)sum+=v[j];
 return sum;
}
// Scatter one incoming parcel onto the actual impact cells. Same footprint,
// same normalized flux and energy. Skip zero products outside the footprint.
extern "C" int deposit(double* bed,const double* lot,double x,double y,double dx,double rad){
 double weight[K];
 for(int i=0;i<K;i++){
  int u=i%N-10,v=i/N-10;
  double a=u*dx-x,b=v*dx-y;
  double w=u*u+v*v>100?0.:max(0.,1.-(a*a+b*b)/(rad*rad));
  weight[i]=w*w;
 }
 double total=pair_sum(weight,K);
 if(total==0.)return 0;
 double portion[COUNT];
 for(int q=0;q<COUNT;q++)portion[q]=lot[q]/total;
 for(int i=0;i<K;i++)if(weight[i]>0.)
  for(int k=0;k<COUNT;k++)bed[i*COUNT+k]+=weight[i]*portion[k];
 return 1;
}

// Single clamped, empty wooden spoon, no ballistic parcel or second moving
// tool. Integrate the twelve original substeps in one call across the Python
// boundary. State is read from this tick and written back before heat/flow.
extern "C" void stir_step(double* q,double* v,const double* goal,double* force,
    double* peak,const double* support,const double* field,double* mean_drag,
    double* result,double m,double inertia,double r,double b,double height,
    double dx,double floor_z,double dt){
 double& work=result[0];double& depth=result[1];double& stand=result[2];
 double& shear=result[3];double& rub=result[4];double& press=result[5];
 auto length=[&](){return sqrt(force[0]*force[0]+force[1]*force[1]+force[2]*force[2]);};
 for(int step=0;step<12;++step){
  double d=hypot(q[0]-support[0],q[1]-support[1]);
  double base=d<.126?floor_z:0.;
  double drag[3]={};
  if(d<.104){
   int k=220+int(nearbyint(q[0]/dx))+21*int(nearbyint(q[1]/dx));
   depth=field[6*k];
   double wet=sat((depth+.002-(q[2]-base))/.005);
   double normal=clamp(500*(base+.003-q[2]),0.,1.8);
   double damp=.24*normal+wet*(1.8+depth*47);
   drag[0]=v[0]*damp;drag[1]=v[1]*damp;drag[2]=-normal;
   shear+=wet/12;rub+=(drag[0]*v[0]+drag[1]*v[1])/12;press+=normal/12;
   for(int j=0;j<3;j++)mean_drag[j]+=drag[j]/12;
  }
  for(int j=0;j<4;j++)force[j]=((goal[j]-q[j])*2600-v[j]*94)*(j==3?inertia:m);
  force[2]+=9.81*m;
  const double scale=min(1.,16/(1.e-12+length()));
  for(int j=0;j<3;j++)force[j]*=scale;
  force[3]=clamp(force[3],-.68,.68);
  peak[0]=max(peak[0],length());peak[1]=max(peak[1],abs(force[3]));
  for(int j=0;j<3;j++)v[j]+=(force[j]-drag[j])*(dt/m);
  v[2]-=9.81*dt;v[3]+=dt*force[3]/inertia;
  double power=0;
  for(int j=0;j<4;++j){q[j]+=v[j]*dt;power+=v[j]*force[j];}
  work+=dt*power;
  double sn=abs(sin(q[3]));
  double bottom=base-min(-sn*b,height*cos(q[3])-sn*r)+.001;
  stand=0;
  if(q[2]<bottom){
   stand=max(0.,-v[2]*m/dt);q[2]=bottom;v[2]=max(v[2],0.);
  }
 }
}
