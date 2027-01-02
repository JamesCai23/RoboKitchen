// Orthographic twin sensor. Both modalities resolve one live depth test.
#include <algorithm>
#include <vector>
#include <omp.h>
#include <cmath>
#include <cstdint>
#include <cstring>
using namespace std;
struct V{
 float x,y,z;
 V operator+(V a)const{return {x+a.x,y+a.y,z+a.z};}
 V operator-(V a)const{return {x-a.x,y-a.y,z-a.z};}
 V operator*(float a)const{return {x*a,y*a,z*a};}
 float dot(V a)const{return x*a.x+y*a.y+z*a.z;}
 V cross(V a)const{return {y*a.z-z*a.y,z*a.x-x*a.z,x*a.y-y*a.x};}
 V norm()const{return *this*(1.f/sqrtf(dot(*this)+1e-24f));}
};
struct Mesh{int first,last,begin,end,id,k,gate;};
struct Src{V v,c,n;float layer,rim,rod_angle,rod_curve,adipose;};
struct Out{V p,w,n,c,sh;float temp;};
struct Pixel{int tri;float a,b;};
extern "C" void rgb_residual(const unsigned char* current,const unsigned char* previous,
                             unsigned char* output,int pixels){
 for(int i=0;i<pixels;i++){
  const int j=3*i;
  const int green=int(current[j+1])-previous[j+1];
  output[j]=current[j]-previous[j]-green;
  output[j+1]=green;
  output[j+2]=current[j+2]-previous[j+2]-green;
 }
}
// One bit per pixel identifies the changed RGB triplets. Store the same
// modular green residuals as the dense predictor, in original raster order.
extern "C" int rgb_changed_residual(const unsigned char* current, const unsigned char* previous,
                                    unsigned char* output, int pixels) {
 const int mask_bytes = (pixels + 7) / 8;
 unsigned char* changed = output + mask_bytes;
 for (int first = 0; first < pixels; first += 8) {
  unsigned char mask = 0;
  for (int bit = 0; bit < 8 && first + bit < pixels; ++bit) {
   const int j = 3 * (first + bit);
   const int red = int(current[j]) - previous[j];
   const int green = int(current[j+1]) - previous[j+1];
   const int blue = int(current[j+2]) - previous[j+2];
   const unsigned int different = (red | green | blue) != 0;
   mask |= different << bit;
   // Unchanged pixels leave the cursor for the next triplet. The output
   // allocation has room for every input pixel, including the last one.
   changed[0] = static_cast<unsigned char>(red - green);
   changed[1] = static_cast<unsigned char>(green);
   changed[2] = static_cast<unsigned char>(blue - green);
   changed += 3 * different;
  }
  output[first / 8] = mask;
 }
 return int(changed - output);
}
static vector<Out> v;static vector<Pixel> pix;static vector<float> depth,shadow;
const int W=1152,H=648,S=896;
static float sat(float x){return min(1.f,max(x,0.f));}
static float grainhash(int x,int y){
 uint32_t h=uint32_t(x)*374761393u+uint32_t(y)*668265263u;h=(h^(h>>13))*1274126177u;return (h^(h>>16))*(1.f/4294967296.f);
}
static float noise(float x,float y){
 int i=floorf(x),j=floorf(y);float a=x-i,b=y-j;
 return ((1-a)*grainhash(i,j)+a*grainhash(i+1,j))*(1-b)+((1-a)*grainhash(i,j+1)+a*grainhash(i+1,j+1))*b;
}
template<bool shade> inline void raster(V p,V q,V r,int tri,int lo,int hi){
 constexpr int w=shade?W:S,h=shade?H:S;
 int l=max(0,int(ceilf(min({p.x,q.x,r.x})))),u=min(w-1,int(floorf(max({p.x,q.x,r.x}))));
 if(l>u)return;
 int t=max(0,int(ceilf(min({p.y,q.y,r.y})))),b=min(h-1,int(floorf(max({p.y,q.y,r.y}))));
 t=max(t,lo);b=min(b,hi-1);if(t>b)return;
 V a=q-p,c=r-p;
 float d=1/(a.x*c.y-a.y*c.x);
 if(!isfinite(d))return;
 float dx=c.y*d,dy=-c.x*d,ex=-a.y*d,ey=a.x*d;
 float* z=shade?depth.data():shadow.data();
 for(int j=t;j<=b;++j){
  float s=dx*(l-p.x)+dy*(j-p.y),e=ex*(l-p.x)+ey*(j-p.y);
  // Clip to the triangle's scanline span before depth testing, including very large off-frame faces.
  int start=l,end=u;
  if(u-l>26){
   float low=0,high=u-l;
   auto bound=[&](float b,float m){
    if(m>1e-16f)low=max(low,-b/m);
    else if(m<-1e-16f)high=min(high,-b/m);
    else if(b<0)high=-1;
   };
   bound(s+.00004f,dx);bound(e+.00004f,ex);bound(1.00004f-s-e,-dx-ex);
   if(low>high)continue;
   start=l+int(low);end=min(u,l+int(high)+1);
   s+=dx*(start-l);e+=ex*(start-l);
  }
  for(int i=start;i<=end;++i,s+=dx,e+=ex){
   if(s<-.00002f || e<-.00002f || s+e>1.00002f)continue;
   float h=p.z+a.z*s+c.z*e;
   if(shade&&h>.40f)continue;
   if(h>z[j*w+i]){z[j*w+i]=h;if(shade)pix[j*w+i]={tri,s,e};}
  }
 }
}
static float tissue(const float* s,float level,float rim,int inner,int outer){
 int j=min(19,int(level));
 float normal=s[inner+j]+(level-j)*(s[inner+j+1]-s[inner+j]);
 float edge=s[outer+j]+(level-j)*(s[outer+j+1]-s[outer+j]);
 return normal+rim*(edge-normal);
}
template<bool optical=true>
static void deform(const Mesh &a, float *s,V &u,V &c,V &norm,float &temp,float layer,float rim,float rod_angle,float rod_curve,float fat){
   if(a.k==2){
    if constexpr(optical){
    float d=sat(layer)*20;
    temp=tissue(s,d,rim,20,80);
    float pk=tissue(s,d,rim,41,101);
    float dry=sat((pk-56)/24),pink=sat((pk-30)/26);
    float crust=sat((u.z>0?s[14]:s[13])*sat((fabsf(layer-.5f)-.36f)*8.5f));
    float along=u.x+u.y*.36f;
    float lateral=u.y-u.x*.24f;
    float fibre=noise(142.f*along,830.f*lateral+86.f*u.z);
    float lobe=noise(131.f*u.x+33.f*u.z,204.f*u.y);
    float lean=.75f+.28f*fibre+.12f*lobe;
    // Denaturation changes the lean pigment. The original marbling continues
    // through both sides of a fracture and remains distinct in warm tissue.
    V warm=V{.80f,.545f,.512f}*lean;
    V done=V{.62f,.52f,.436f}*(.60f+.25f*fibre+.28f*lobe);
    V muscle=c*(1-pink)+warm*pink;
    muscle=muscle*(1-dry)+done*dry;
    float spot=noise(275.f*along+38.f*u.z,410.f*lateral);
    float roast=.41f+.62f*lobe+.20f*fibre+.26f*spot;
    c=muscle*(1-crust)+V{.45f,.349f,.266f}*(roast*crust);
    V septum=V{.91f,.82f,.69f}*(.82f+.17f*fibre);
    float connective=fat*(.78f-.28f*crust)*pink;
    c=c*(1-connective)+septum*connective;
    }
    u.x*=1-.05f*s[15];u.y*=1-.07f*s[15];u.z*=1-.06f*s[15];
   } else if(a.k==3||a.k==5){
    u.z-=s[15]*.0025f*sinf(66*(u.x+u.y));
    // Loss of turgor relaxes the fanned fibres. Long axes are preserved.
    // The released stems contract across the grain as water escapes.
    if(a.k==5){
     // Loss of adhesion permits differential axial slip among the cut
     // stems. Twist and gravitational sag act about each tuft's own axis.
     if(layer!=0.f){
      int start=layer>0.f?20:23;
      u=u+V{s[start],s[start+1],s[start+2]}*fabsf(layer);
     }
     float strain=s[15],phase=.718f*a.id;
     float span=u.x-(s[77]<0.f?-.054f:0.f);
     u.x+=strain*(.011f*sinf(79.f*u.z+63.f*u.y+phase)+.005f*sinf(rod_angle*26.f+phase));
     float dx=u.x-s[77],dy=u.y-s[78],dz=u.z-s[79];
     float angle=strain*(.53f*sinf(43.f*dx+phase)-.24f*sinf(phase));
     float cs=cosf(angle),sn=sinf(angle);
     float sag=strain*fminf(1.f,dx*dx*815.f)*.011f;
     u.y=s[78]+(.80f+.20f*(1.f-strain))*(cs*dy-sn*dz)
         +.004f*strain*(sinf(60.f*dx+phase)-sinf(phase))-sag*s[10];
     u.z=s[79]+(1.f-.12f*strain)*(sn*dy+cs*dz)
         +.003f*strain*(cosf(49.f*dx+phase)-cosf(phase))-sag*s[11];
     float half_angle=.5f*strain*rod_curve*span;
     float direction=strain*rod_angle+half_angle;
     float length=span*(fabsf(half_angle)<1.e-6f?1.f:sinf(half_angle)/half_angle);
     float lateral=length*sinf(direction)/fmaxf(1.e-8f,hypotf(s[10],s[11]));
     u.x+=length*cosf(direction)-span;
     u.y-=lateral*s[11];u.z+=lateral*s[10];
     // Hot clustered stems close the air spaces between neighbouring
     // fibres in the transverse gravity direction.
     float packing=.46f*strain*((u.y-s[78])*s[10]+(u.z-s[79])*s[11]);
     u.y-=packing*s[10];u.z-=packing*s[11];
     const float xi=sat((span-(s[77]<0.f?.009f:0.f))/(s[77]<0.f?.045f:.086f));
     const float mode=.5f*xi*xi*(3.f-xi);
     const int channel=26+2*int(rim);
     u.y+=mode*s[channel];u.z+=mode*s[channel+1];
     // Same projected cooked tuft as support.wilt, including cap triangles.
     const float tx=-s[11],tz=s[10],side=tx*(u.y-s[78])+tz*(u.z-s[79]);
     float rel=u.x-s[77],wilted=strain*strain;
     const float bunch=phase+5.3f*rod_angle+.061f*rod_curve;
     rel+=wilted*(-.178f*rel+.0037f*sinf(148.f*side+bunch));
     float bendwave=.0040f*sinf(92.f*rel+bunch)+.0024f*cosf(150.f*rel+2.6f*bunch);
     float shift=wilted*(-.265f*side+bendwave+.00105f*sinf(246.f*side+50.f*rel+phase));
     u.x=rel+s[77];
     u.y+=shift*tx;u.z+=shift*tz;
    }else {
     float along=u.y-s[78],side=u.z-s[79],phase=1.91f*a.id;
     u.x=u.x*(1-.29f*s[15])+s[15]*(.0036f*sinf(phase)*(along/.029f)*(along/.029f)
                   +.0018f*cosf(phase+63.f*along)*side/.024f);
     u.z=u.z*(1-.105f*s[15])+.0025f*s[15]*sinf(phase+74.f*along);
    }
    if constexpr(optical){
     c=c*(1-.065f*s[15]-.085f*s[16]);
     float stain=s[19]*(.65f+.35f*noise(91.f*u.x,127.f*(u.y+u.z)));
     c=c*(1.f-.36f*stain)+V{.055f,.022f,.005f}*stain;
    }
   }else if(a.k==7 && a.gate){
    float side=u.x<0?-1:1,r=fabsf(u.x)-.099f,d=min(.026f,r),h=max(0.f,r-.026f);
    float q=s[13],z=u.z;
    u.x=side*(.099f+d*cosf(q*.5f)+h*cosf(q));u.z=z+sin(q*.5f)*d+sin(q)*h;
    float angle=r<.026f?q*.5f:q;
    float crease=sat(14*fabsf(u.y)-.5f);
    u.z+=crease*.0016f*sinf(u.x*167+1.8f*sinf(128*u.y))*q;
    norm.x+=.46f*(noise(u.x*106,u.y*88)-.5f);
    norm.y+=.53f*(noise(u.x*97,u.y*120)-.5f);norm={norm.x*cosf(angle)-side*norm.z*sinf(angle),norm.y,side*norm.x*sinf(angle)+norm.z*cosf(angle)};
   }else if(a.k==23){u=u*s[15];c=V{.92f,.79f,.56f}*(1-s[16])+c*s[16];}
   else if(a.k==14)u=u*s[15];
   else if(a.gate==4||a.gate==5){
    float theta=atan2f(u.y,u.x),rad=sqrtf(u.x*u.x+u.y*u.y)/(a.gate==5?.080f:.103f);
    float pin=.48f*sinf(3*theta+.7f)+.31f*sinf(5*theta-1.2f)+.21f*cosf(9*theta+.3f);
    float r=sqrtf(s[44]*(1.f+s[45]*pin));
    u.x=u.x*r+s[47];u.y=u.y*r+s[48];
    // The central depth integrates to the dispensed volume over these triangles.
    u.z=(a.gate==5?.005f:.007f)+s[46]*(1.f-.99f*powf(rad,8.f));
    c=V{.247f,.199f,.109f}*(1-s[21])+V{.302f,.147f,.049f}*s[21];
    c=c+V{.32f,.25f,.12f}*(sat(.15f*s[17])*noise(500*u.x,500*u.y));
    // The local residue density is in g/m^2. A darkened attachment is
    // visible through oil before it dissolves in the stirred solvent.
    float density=0;
    for(int ix=34;ix<44;ix+=5)if(s[ix]>0){
     float x=(u.x-s[ix+1])/s[ix+3],y=(u.y-s[ix+2])/s[ix+4];
     density+=s[ix]*expf(-.5f*(x*x+y*y))/(6.2831853f*s[ix+3]*s[ix+4]);
    }
    float blotch=.45f+1.10f*noise(390*u.x+69*u.y,344*u.y);
    float deposit=1.f-expf(-.0011f*density*blotch);
    c=c*(1.f-deposit)+V{.215f,.082f,.032f}*((.49f+.48f*blotch)*deposit);
    u.z+=min(.0018f,density*blotch*.00000090f);
   }
   else if(a.gate==3)u.z=.004f+(u.z-.004f)*s[15];
   else if((a.k==8 || a.k==11) && s[63]>0){
    // The tang and pad flex about the hinge. The rivet stays at its
    // original radius, and closure reaches its full travel at the jaw.
    float arm=sat((u.y+.184f)/.142f);
    u.x*=1-(1-s[63])*arm;
   }

 // Local elastic spreading by the actual bevel on a damaged seam.
 if(s[64]!=0){
  V n={s[65],s[66],s[67]},forward={s[68],s[69],s[70]},up={s[71],s[72],s[73]};
  V offset=u-V{s[74],s[75],s[76]};
  float h=up.dot(offset),y=forward.dot(offset),x=n.dot(offset);
  float toe=sat((y-.0484f)/.0616f);
  float d=h-.017f*toe*toe;
  // The cut propagates into a compressed zone ahead of the edge.
  // Edge length, heel width, toe curvature and thickness come from the blade.
  float relief=a.k==2?.0045f:a.k==3?.0070f:.002f;
  if(y>-.1135f&&y<.1135f&&h<.078f&&d>-relief){
   float half=(a.k==2?.00055f:a.k==3?.00052f:.00028f)+(.00099f-.00491f*y)*(.42f+.62f*sat(d/.037f));
   // Keep the map strictly monotone in the normal direction. A rigid
   // projection folds neighbouring triangles onto one plane at the lip.
   // The normal strain is finite over the compressed process zone.
   const float ratio=(a.k==2?.24f:a.k==3?.105f:.12f);
   const float reach=(a.k==2?.0029f:a.k==3?.009f:.003f);
   float move=max(0.f,half+ratio*reach-(1.f-ratio)*x*s[64]);
   float spread=a.k==3?.0038f:a.k==2?.0012f:0.f;
   float rolloff=sat((.078f-h)/.023f)*sat((.1135f-fabsf(y))/.0033f);
   if(fabsf(x)<(a.k==3?.023f:.011f))
    u=u+n*(s[64]*move*rolloff*sat(1.f+min(0.f,d+spread)/(relief-spread)));
  }
 }
}
extern "C" void sample_points(Mesh* meshes,Src* src,float* state,int m,V* pts){
 const auto& a=meshes[m];float* s=state+122*a.id;
 for(int i=a.first;i<a.last;i++){
  const auto& b=src[i];V u=b.v,n=b.n,c=b.c;float t=s[12];
  deform<false>(a,s,u,c,n,t,b.layer,b.rim,b.rod_angle,b.rod_curve,b.adipose);
  pts[i-a.first]=u;
 }
}
extern "C" void sample_mesh(Mesh* meshes,Src* src,float* state,int m,V* pts,V* colors){
 auto a=meshes[m];float *s=state+122*a.id;
 for(int i=a.first;i<a.last;i++){
  V u=src[i].v,n=src[i].n,c=src[i].c;float t=s[12];deform(a,s,u,c,n,t,src[i].layer,src[i].rim,src[i].rod_angle,src[i].rod_curve,src[i].adipose);
  pts[i-a.first]=u;
  if(a.k==2){
   float dose=u.z>0?s[17]:s[18];
   if(fabsf(u.z)>.0075 && grainhash(floorf(1410*u.x),floorf(1410*u.y))<dose*.055f)c=c*.32f;
   float sauce=s[16]*sat(.92f+u.y*22-.7f*noise(u.x*130,u.y*90));
   c=c*(1-.27f*sauce)+V{.16f,.055f,.008f}*sauce;
  }
  colors[i-a.first]={powf(sat(c.x),2.2f),powf(sat(c.y),2.2f),powf(sat(c.z),2.2f)};
 }
}
extern "C" void render(int count,Mesh* meshes,Src* src,int* f,int* owner,float* state,int* enabled,float* bounds,float* cam,unsigned char* rgb,unsigned short* sensor,float* zs){
 int n=meshes[count-1].last;v.resize(n);pix.resize(W*H);depth.assign(W*H,-100);shadow.assign(S*S,-100);
 V center={cam[0],cam[1],cam[2]},eye=V{cam[4],cam[5],cam[6]}.norm();
 V right=V{0,0,1}.cross(eye).norm(),down=right.cross(eye);
 V light=V{-.52f,-.35f,.88f}.norm(),halfway=(light+eye).norm();
 float scale=W/cam[3],ls=S/(cam[3]+.08f);
 auto project=[&](V w){V d=w-center;return V{W/2+right.dot(d)*scale,H/2+down.dot(d)*scale,eye.dot(d)};};
 auto sun=[&](V w){V d=w-center;return V{S/2+(d.x+.591f*d.z)*ls,S/2+(d.y+.398f*d.z)*ls,d.z};};
 vector<int> active(count,0);
 #pragma omp parallel for schedule(dynamic,8) num_threads(4)
 for(int m=0;m<count;++m){
  auto &a=meshes[m];if(!enabled[m])continue;float *s=state+122*a.id;
  V pos={s[0],s[1],s[2]};if(fabsf(pos.x-center.x)>cam[3]*.68f+.33f && a.k!=0 && a.id>3 && a.k!=28)continue;
  auto rot=[&](V p){return V{s[3]*p.x+s[4]*p.y+s[5]*p.z,s[6]*p.x+s[7]*p.y+s[8]*p.z,s[9]*p.x+s[10]*p.y+s[11]*p.z};};
  V lo={bounds[6*m],bounds[6*m+1],bounds[6*m+2]},hi={bounds[6*m+3],bounds[6*m+4],bounds[6*m+5]};
  V mid=rot((lo+hi)*.5f)+pos;float radius=sqrtf((hi-lo).dot(hi-lo))*.5f+.01f;
  V pc=project(mid),sc=sun(mid);
  if(a.k!=7 && (fabsf(pc.x-W/2)>W/2+scale*radius || fabsf(pc.y-H/2)>H/2+scale*radius) &&
    (fabsf(sc.x-S/2)>S/2+ls*radius*1.25f || fabsf(sc.y-S/2)>S/2+ls*radius*1.25f))continue;
  active[m]=1;for(int i=a.first;i<a.last;i++){
   auto b=src[i];V u=b.v,norm=b.n,c=b.c;float temp=s[12];
   deform(a,s,u,c,norm,temp,b.layer,b.rim,b.rod_angle,b.rod_curve,b.adipose);
   V w=rot(u)+pos;
   v[i]={project(w),w,rot(norm),c,sun(w),temp};
  }
 }
 #pragma omp parallel num_threads(4)
 {
  int l=omp_get_thread_num(),nt=omp_get_num_threads();
  int y0=l*H/nt,y1=(l+1)*H/nt,z0=l*S/nt,z1=(l+1)*S/nt;
  for(int m=0;m<count;m++)if(active[m]){
   auto &a=meshes[m];
   for(int j=a.begin;j<a.end;j++){
    auto &p=v[f[3*j]], &q=v[f[3*j+1]],&r=v[f[3*j+2]];
    if(max({p.p.y,q.p.y,r.p.y})>=y0 && min({p.p.y,q.p.y,r.p.y})<y1)raster<true>(p.p,q.p,r.p,j,y0,y1);
    if(max({p.sh.y,q.sh.y,r.sh.y})>=z0 && min({p.sh.y,q.sh.y,r.sh.y})<z1)raster<false>(p.sh,q.sh,r.sh,j,z0,z1);
   }
  }
 }
 memset(sensor,0,W*H/16*6);memset(zs,0,W*H/16*4);
 #pragma omp parallel for schedule(dynamic,4608) num_threads(4)
 for(int i=0;i<W*H;i++){
  int x=i%W,y=i/W;
  if(depth[i]<-90){rgb[3*i]=46;rgb[3*i+1]=41;rgb[3*i+2]=39;continue;}
  auto [j,a,b]=pix[i];int ia=f[3*j],ib=f[3*j+1],ic=f[3*j+2];auto &p=v[ia],&q=v[ib],&r=v[ic];
  int m=owner[j],id=meshes[m].id,k=meshes[m].k;float* s=state+id*122;
  float t=1-a-b;
  V w=p.w*t+q.w*a+r.w*b,normal=(p.n*t+q.n*a+r.n*b).norm(),c=p.c*t+q.c*a+r.c*b;
  V local=src[ia].v*t+src[ib].v*a+src[ic].v*b;
  if(normal.dot(eye)<0)normal=normal*(-1);
  float temp=p.temp*t+q.temp*a+r.temp*b;
  // Recover the material coordinate before sampling the finite-volume field.
  if(k==2){
   float d=sat(src[ia].layer*t+src[ib].layer*a+src[ic].layer*b)*20;
   temp=tissue(s,d,sat(src[ia].rim*t+src[ib].rim*a+src[ic].rim*b),20,80);
  }
  if((x&3)==2 && (y&3)==2){
   int u=(y/4)*(W/4)+x/4;sensor[u*3]=lroundf(100*(temp+273.15f));sensor[u*3+1]=id+1;sensor[u*3+2]=m+1;zs[u]=2-depth[i];
  }
  V sh=sun(w);int sx=int(sh.x+.5f),sy=int(sh.y+.5f);float ambient=1;
  if(sx>1&&sx<S-2&&sy>1&&sy<S-2){
   float threshold=sh.z+.0012f+.48f/ls;
   for(int d:{-1,1})for(int e:{-1,1})if(shadow[(sy+d)*S+sx+e]>threshold)ambient-=.105f;
  }
  float xx=1000*local.x,yy=1000*local.y,zz=1000*local.z;
  float micro=grainhash(int(5*xx+zz),int(5*yy+zz))-.5f,rough=.42f,spec=.23f;
  if(k==1||k==15){
   float b=yy+3*sinf(.044f*xx+.09f*yy)+4*noise(xx*.011f,yy*.052f);
   c=c*(.76f+.028f*sinf(1.8*b+2*noise(.08f*xx,.63f*yy))+.29f*noise(.047f*xx,b*.7f)+.17f*noise(.007f*xx,b*.11f)+micro*.09f);
  }else if(k==2){
   float w=yy+.34f*xx+.35f*zz+1.4f*sinf(.24f*xx-.2f*zz)+noise(xx*.37f,yy*.28f);
   float grain=noise(.35f*xx+zz*.09f,w*1.64f);
   float seam=noise(.07f*xx+.02f*zz,w*.29f);
   c=c*(.72f+.23f*grain+.32f*seam+.23f*micro);
   if(seam>.76f)c=c+(V{1,.84f,.69f}-c)*sat((seam-.76f)*2.4f);
   float dose=zz>0?s[17]:s[18];
   if(fabsf(zz)>8 && grainhash(floorf(xx*1.41f),floorf(yy*1.41f))<dose*.055f)c=c*.32f;
   float sauce=s[16]*sat(.92f+yy*.022f-.7f*noise(xx*.13f,yy*.09f));
   c=c*(1-.27f*sauce)+V{.16f,.055f,.008f}*sauce;
   rough=.31f-.16f*sauce;spec=.39f+.51f*sauce;normal=(normal+V{micro*.28f,(grain-.5f)*.4f,0}).norm();
  }else if(k==7||k==8||k==20){
   V reflected=normal*(2*normal.dot(eye))-eye;
   float glass=k==20?.72f:1.f;
   if(k==7)reflected.y+=.34f*(noise(xx*.12f,yy*.124f)-.5f);
   c=c*((.42f+.39f*fabsf(reflected.z)+.28f*sat(6*sinf(9*reflected.y+reflected.x))+.12f*micro)*glass);
   spec=.85f;rough=.21f;
  }else if(k==9){
   float r=xx*xx+yy*yy;
   if(s[19]<0 && r>10200){
    float t=atan2f(yy,xx);float a=14*t+.045f*sqrtf(r);
    if(fabsf(sinf(a))<.085f || (r<20500 && fabsf(cosf(a*2+.06f*sqrtf(r)))>.78f && sinf(a)>.18f))c={.07f,.16f,.36f};
   }rough=.19f;spec=.44f;
  }else if(meshes[m].gate==4){
   float glossy=noise(xx*.048f,yy*.047f);
   normal=(normal+V{.11f*(glossy-.5f),.085f*micro+.15f*(noise(.085f*xx,.093f*yy)-.5f),0}).norm();
   float foam=sat(s[17]*.17f)*sat((temp-86)*.04f);
   c=c+V{.52f,.4f,.28f}*(foam*sat(3*noise(xx*.61f,yy*.61f)-1.8f));
   spec=.92f;rough=.16f;
  }else if(k==10 && s[16]>0 && zz<10){
   float wet=sat(s[16]*.14f-noise(xx*.032f,yy*.042f));
   c=c+V{.23f,.105f,.015f}*wet;spec+=wet*.58f;rough=.2f;
   normal.x+=micro*wet*.66f;
   float foam=sat(s[17]*.17f)*sat((temp-86)*.04f);
   c=c+V{.43f,.37f,.22f}*(foam*sat(3*noise(xx*.61f,yy*.61f)-1.8f));
  }else if(k==3||k==5){
   c=c*(.965f+.09f*noise(xx*2+zz,.16f*yy)+micro*.052f);spec+=s[16]*.32f;
  }else if(k==0)c=c*(.94f+.1f*noise(xx*.035f,yy*.03f)+.07f*micro);
  else if(k==13||k==24||k==23||k==17||k==16){rough=.22f;spec=.66f;}
  float diff=.59f+.465f*max(0.f,normal.dot(light));
  float g=sat(normal.dot(halfway));g*=g;g*=g;g*=g;g*=g;if(rough<.35f){g*=g;g*=g;}
  c=c*(diff*ambient)+V{1,.98f,.93f}*(spec*g*ambient);
  // Single-scattering approximation along the camera ray. Thermometry
  // reads the first opaque surface, excluding optically thin condensate.
  const float *pan=state+3*122;
  if((pan[22]+pan[26]+pan[32])>1.e-7f && fabsf(w.x-pan[0])<.21f && fabsf(w.y-pan[1])<.32f){
   float tau=0.f;
   for(int bin=0;bin<12;bin++){
    float dz=pan[2]+.038f+.020f*bin-w.z;
    if(dz<=0.f||pan[22+bin]<1.e-8f)continue;
    V sample=w+eye*(dz/eye.z);
    float dx=sample.x-pan[0],dy=sample.y-pan[1];
    float radial=sat(1-(dx*dx+dy*dy)/(.012f+.0005f*bin));
    if(radial>0)tau+=pan[22+bin]*radial*noise(dx*38+bin*.32f,dy*32-bin*.41f);
   }
   float scatter=1-expf(-min(.48f,tau*6));
   c=c*(1-scatter)+V{.91f,.89f,.84f}*scatter;
  }
  rgb[i*3]=255*sat(c.x);rgb[i*3+1]=255*sat(c.y);rgb[i*3+2]=255*sat(c.z);
 }
}
