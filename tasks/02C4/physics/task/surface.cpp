#include "parallel.h"
#include <array>
#include <vector>
using namespace strands;
using namespace std;
struct F3{float x,y,z;};
static V cross(V a,V b){return {a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x};}
static V norm(V a){return a*(1./max(a.length(),1.e-9));}
static F3 to32(V p){return {float(p.x),float(p.y),float(p.z)};}
#include "ring.h"
#include <cstring>
template<int sides> static void make_skin(V* points,double*u,double*sauce,double*phase,F3*xyz,F3*color,F3*normals,F3*probe,F3* const *ptrs=nullptr){
 double cs[12],sn[12];for(int i=0;i<12;i++){cs[i]=cos(i*M_PI/6);sn[i]=sin(i*M_PI/6);}
 double ox[8],oy[8];for(int i=0;i<8;i++){ox[i]=cos(i*M_PI/4);oy[i]=sin(i*M_PI/4);}
 // Keep the original transported frame, all 61 rings and both caps.
 #pragma omp parallel for num_threads(3) schedule(static)
 for(int b=0;b<N;b+=K){
  int begin=b/K*61*sides;
  const int idx=3*(b/K);
  auto pos=ptrs?ptrs[idx]:xyz+begin;
  auto col=ptrs?ptrs[idx+1]:(color?color+begin:nullptr);
  auto normal=ptrs?ptrs[idx+2]:normals+begin;
  V tangent[K],c[61],n{};
  for(int j=0;j<K;j++)tangent[j]=(points[b+min(j+1,12)]-points[b+max(0,j-1)])*(j==0||j==12?1:.5);
  double radius[61],coverage[61];
  for(int j=0;j<=60;j++){
   int i=j/5,l=min(i+1,12);double t=j*.2-i;
   V a=points[b+i],d=points[b+l]-a;
   V delta=(d*(2*t-1)+tangent[i]*(1-t)-tangent[l]*t)*(t*(1-t));
   double w=u[b+i]*(1-t)+u[b+l]*t;
   c[j]=a+d*t+delta.cap(.00015+.00047*min(1.,w/1.4));
   radius[j]=.0009*(1+.28*w);coverage[j]=sauce[b+i]*(1-t)+sauce[b+l]*t;
  }
  double ph=phase[b/K];
  for(int j=0;j<=60;j++){
   V d=norm(c[min(j+1,60)]-c[max(j-1,0)]);
   n=norm(j?n-d*n.dot(d):cross(d,fabs(d.z)>.93?V{0,1,0}:V{0,0,1}));
   V bin=cross(d,n);
   double wet=coverage[j],s=.87*wet;
   V rgb{};
   if(col)rgb=(V{.82,.56,.165}*(1-s)+V{.65,.155,.026}*s)*(1+.125*sin(.9*ph)+.058*sin(ph+.52*.2*j)*wet);
   if constexpr(sides==12)
      ring<12>(n,bin,c[j],radius[j],rgb,wet,cs,sn,pos,normal,col);
   else{
      ring<8>(n,bin,c[j],radius[j],rgb,wet,ox,oy,pos,normal,col);
      // The glass clearance diagnostic retains all original quadrature
      // points, independently of the optical cross section.
      ring<12>(n,bin,c[j],radius[j],rgb,wet,cs,sn,probe+(b/K*61+j)*12,nullptr,nullptr);
   }
   pos+=sides;normal+=sides;if(col)col+=sides;
  }
  // Keep the full-resolution diagnostic in the original material order.
  if constexpr(sides==12)
   if(ptrs)std::memcpy(probe+begin,ptrs[idx],61*12*sizeof(F3));
 }
}
extern "C" void batch_skin(int sides,V*x,double*u,double*s,double*p,F3*probe,F3* const *ptrs){
 if(sides==12)make_skin<12>(x,u,s,p,nullptr,nullptr,nullptr,probe,ptrs);
 else make_skin<8>(x,u,s,p,nullptr,nullptr,nullptr,probe,ptrs);
}
extern "C" void skin(V*x,double*u,double*s,double*p,F3*q,F3*c,F3*n){
 make_skin<12>(x,u,s,p,q,c,n,nullptr);
}
extern "C" void skin_wide(V*x,double*u,double*s,double*p,F3*q,F3*c,F3*n,F3*probe){
 make_skin<8>(x,u,s,p,q,c,n,probe);
}
// Search exact, finite material edges in the neighborhood of each visible hit.
// Material coordinates are retained so that temperature can be recomputed independently.
#include "ray_grid.h"
// Sequential reduced mass impulses in the same nearest-edge order as sauce.py.
extern "C" void bed(int n,int64_t*h,int64_t*i,int64_t*well,double*t,V*normal,double*gap,
                    double*fm,double*mass,V*v,V*temp,V*delta,double*slip,double dt){
 for(int j=0;j<n;j++){
  int a=h[j],b=i[j];V u=normal[j];double l=1.-t[j],r=t[j];
  double eff=1./(1./fm[a]+l*l/mass[b]+r*r/mass[b+1]);
  V rel=v[b]*l+v[b+1]*r-temp[a];double vn=rel.dot(u);
  double dv=min(.18,max(0.,.78*vn-.28*gap[j]/dt));
  if(dv==0.)continue;
  V tangent=rel-u*vn;
  V impulse=(u*dv+tangent*min(.58,.34*dv/max(1.e-9,tangent.length())))*eff;
  V jt=impulse-u*impulse.dot(u);
  slip[well[j]]+=max(0.,jt.dot(tangent)-.5*jt.sq()/eff);
  delta[a]+=impulse;temp[a]+=impulse*(1./fm[a]);
  v[b]-=impulse*(l/mass[b]);v[b+1]-=impulse*(r/mass[b+1]);
 }
}
// Dry elastic beam projection, using exactly the original three passes.
// This path is for dry semolina only. Partially hydrated material retains
// the full flex and curvature terms in Strands.step.
extern "C" void dry_project(V*x,const unsigned char *links,const double*force,double inertia){
 constexpr double seg=.125/12;
 double shi[26],span[26],mean=0;
 for(int a=0;a<26;a++){
   span[a]=(a%13)*seg-(a<13?.125:0);
   double r=fabs(span[a])/.125;
   shi[a]=1.-r*r*(3.-r)*.5;mean+=shi[a]/26;
 }
 for(int b=0;b<N;b+=26){
   V*q=x+b;
   for(int pass=0;pass<3;pass++){
     for(int h=0;h<=13;h+=13){
       V*p=q+h,dp[12],center{};
       for(int j=0;j<12;j++){
         V d=p[j+1]-p[j];
         dp[j]=d*(.49*(1.-seg/max(1.e-7,d.length())));
       }
       for(int j=0;j<12;j++)p[j+1]-=dp[j];
       for(int j=0;j<12;j++)p[j]+=dp[j];
       for(int j=0;j<13;j++)center+=p[j];
       V chord=p[12]-p[0],dir=chord*(1./max(1.e-8,chord.length()));
       for(int j=0;j<13;j++)p[j]+=(center*(1./13)+dir*(j*seg-.0625)-p[j])*.82012;
     }
     if(links[b/26]){
       V bridge=(q[13]-q[12])*.5;
       q[12]+=bridge;q[13]-=bridge;
       V elbow=(q[11]+q[14])*.5-(q[12]+q[13])*.5;
       q[12]+=elbow*.48;q[13]+=elbow*.48;
     }
   }
   if(!links[b/26])continue;
   V axis=q[25]-q[0],center{};
   axis=axis*(1./max(1.e-8,axis.length()));
   double def=force[b/26]*.015625/(48*2.4e9*inertia);
   V normal=V{0,0,1}-axis*axis.z;
   for(int j=0;j<26;j++)center+=q[j];
   for(int j=0;j<26;j++)q[j]=center*(1./26)+axis*span[j]+normal*(def*(shi[j]-mean));
 }
}

// Integral of max(0, level - worldHeight(x,y)) over the exact cup polygon.
// Each affine triangle contributes its area times mean vertex depth.
struct Vertex {double x,y,h;};
static double vol(const double *xy,const double *z,double level){
    Vertex p[98];int n=0;
    for(int i=0,j=95;i<96;j=i++){
        double a=level-z[j],b=level-z[i];
        if((a>0)!=(b>0)){
            double f=a/(a-b);
            p[n++]={xy[2*j]+f*(xy[2*i]-xy[2*j]),xy[2*j+1]+f*(xy[2*i+1]-xy[2*j+1]),0};
        }
        if(b>0)p[n++]={xy[2*i],xy[2*i+1],b};
    }
    double v=0;
    for(int j=2;j<n;j++){
        auto a=p[0],b=p[j-1],c=p[j];
        v+=((b.x-a.x)*(c.y-a.y)-(b.y-a.y)*(c.x-a.x))*(a.h+b.h+c.h);
    }
    return v/6.;
}
extern "C" double fill_level(double *xy,double *z,double lo,double hi,double target,double nz){
    auto bottom=nz>0?z:z+96,top=nz>0?z+96:z;
    // Same 24 bisections. The last mesh still uses the convex hull.
    for(int i=0;i<23;i++){
        double mid=(lo+hi)*.5;
        if(vol(xy,bottom,mid)-vol(xy,top,mid)<fabs(nz)*target)lo=mid;
        else hi=mid;
    }
    return (lo+hi)*.5;
}

// Deform only changed tissue, using the original double material coordinates.
// Compare the actual USD float payload before creating a Vt array or sending
// a notice. One bit per attribute, separate from the native rigid transform.
#include <cstring>
extern "C" void tissue(int count,const int *kind,const int *offset,const V *v,const V *base,
        const V *state,V *previous,F3*positions,F3*colors,unsigned char*dirty){
 for(int i=0;i<count;i++){
    dirty[i]=0;
    if(!kind[i] || (kind[i]==1 && state[i].x<=1.e-5))continue;
    // Material-space bounds relative to the last published sample of EACH
    // channel. No accumulation of incremental errors. Finite strain on
    // mince is a scalar, and mushroom bending is quadratic in local z.
    auto [a,b,c]=state[i];
    V &last=previous[i],&rgbLast=previous[count+i];
    bool shape=false,tint=false;
    if(kind[i]==1){
        const double scale=1-.044*a-.30*c;
        shape=!(fabs(scale-last.x)<=.000040);
        // Preserve the entire denaturation/browning response.
        tint=(a!=rgbLast.x || b!=rgbLast.y);
        if(shape)last.x=scale;
    }else if(kind[i]==3){
        shape=!(fabs(a-last.x)<=.000010 && fabs(b-last.y)<=.000010 &&
                 fabs(c-last.z)<=.000010);
        tint=!(fabs(c-rgbLast.z)<=.000008);
        if(shape)last=state[i];
    }else tint=!(fabs(a-rgbLast.x)<=.000003 && fabs(b-rgbLast.y)<=.000003);
    if(tint)rgbLast=state[i];
    if(shape){
        const double shrink=1-.044*a-.30*c;
        for(int j=offset[i];j<offset[i+1];j++){
            V p=v[j];
            if(kind[i]==1)p=p*shrink;
            else{
                p.z*=1-a;p.x*=1-.43*b;p.y*=1-.43*b;
                p.x+=c*(p.z*p.z)*4.3;
            }
            auto xyz=to32(p);
            if(memcmp(&xyz,positions+j,sizeof(F3))){
                positions[j]=xyz;dirty[i]|=1;
            }
        }
    }
    if(tint){
        for(int j=offset[i];j<offset[i+1];j++){
            V t=base[j];
            if(kind[i]==1){
                double grain=.16+1.59*t.x+.53*t.y;
                V cooked=(V{.213,.082,.026}*grain)*(1-.17*b);
                V denatured=t*(1-a)+(V{.31,.189,.098}*grain)*a;
                t=denatured*(1-b)+cooked*b;
            }else if(kind[i]==2){
                V coeff=t.x<.12?V{-.28,.18,.19}:V{.14,.30,.52};
                t=V{t.x*(1-a*coeff.x),t.y*(1-a*coeff.y),t.z*(1-a*coeff.z)}*(1-.08*b);
            }else t={t.x*(1-c*.18),t.y*(1-c*.27),t.z*(1-c*.32)};
            auto rgb=to32(t);
            if(memcmp(&rgb,colors+j,sizeof(F3))){
                colors[j]=rgb;dirty[i]|=2;
            }
        }
    }
 }
}

// Reuse storage on the single ordered writer. Metadata is rebuilt from
// the current native ID table on every exposure, including sparse IDs.
extern "C" int register_rays(int n,int count,const int64_t *code,const uint16_t *paths,
        const uint16_t *temp,const float *depth,const uint32_t *ids,const V *basis,
        uint16_t *owner,uint16_t *ck,uint16_t *yx,V *hits){
    struct Item { uint32_t key; uint16_t path; };
    unsigned size=16;
    while(size<2u*unsigned(count))size*=2;
    static thread_local vector<Item> map;
    map.assign(size,{});
    auto find=[&](uint32_t key)->Item&{
        auto i=(key*2654435761u)&(size-1);
        while(map[i].path && map[i].key!=key)i=(i+1)&(size-1);
        return map[i];
    };
    for(int i=0;i<count;i++)if(code[i]>=0&&code[i]<=UINT32_MAX)
        find(code[i])={uint32_t(code[i]),paths[i]};
    int pairs=0;
    for(int i=0;i<n;i++){
        auto path=(isfinite(depth[i])&&depth[i]>0)?find(ids[i]).path:0;
        owner[i]=path;ck[i]=temp[path];
        if(path!=1)continue;
        int y=i/288,z=i%288;
        yx[2*pairs]=y;yx[2*pairs+1]=z;
        hits[pairs++]=basis[0]+(basis[1]+basis[2]*((4*z+2.5-576)/960)-
                               basis[3]*((4*y+2.5-324)/960))*depth[i];
    }
    return pairs;
}

// New, private Vt array. A strip spans exactly 5 * 12 * 2 triangles.
// Each worker writes disjoint contiguous strips. End caps retain their IDs.
extern "C" void pack_faces(int n,const int* blocks,const int* caps,int nc,
                           const int64_t* order,int* dest,int width){
 #pragma omp parallel for schedule(static) num_threads(3)
 for(int j=0;j<n;j++)
     std::memcpy(dest+j*width,blocks+order[j]*width,width*sizeof(int));
 std::memcpy(dest+n*width,caps,nc*sizeof(int));
}

// Compute directly into USD precision after the same binary64 wave sum.
// Static disk coordinates, bubble seeds and dome profile stay on the host.
extern "C" void liquid_vertices(int n,const double* disk,int sites,const double* seed,
    int nv,const V* dome,const double* a,const double* col,F3* pts,F3* tint){
    auto [px,py,z,depth,rim,sx,sy,wake,ix,iy,impact,boil,t,vapor]=
        *reinterpret_cast<const double(*)[14]>(a);
    for(int i=0;i<n;i++){
        double x=disk[2*i]*rim,y=disk[2*i+1]*rim;
        double X=x+px,Y=y+py,dx=X-sx,dy=Y-sy;
        double dist=sqrt(dx*dx+dy*dy);
        double wave=wake*exp(-dist/.051)*sin(dist*230.-t*25.);
        wave+=.00085*boil*(sin(180*x+19*t)*cos(230*y-11*t)+.6*sin(x*300+y*160-27*t));
        wave+=.0011*exp((sqrt(x*x+y*y)-rim)/.0015);
        pts[i]=to32({X,Y,z+depth+max(-depth*.88,wave)});
        double s=1.+std::clamp(wave/.008,-.35,.35);
        tint[i]=to32({col[0]*s,col[1]*s,col[2]*s});
    }
    int id=n;
    for(int s=0;s<sites;s++,seed+=5){
        double p=vapor*seed[2]+seed[3];
        double rad=boil*(.0012+.0042*seed[4])*sqrt(p-floor(p));
        V center{px+seed[0]*rim,py+seed[1]*rim,z+depth-.14*rad};
        for(int j=0;j<nv;j++,id++){
            pts[id]=to32(center+dome[j]*rad);
            double h=pow(dome[j].z,5.);
            tint[id]=to32({col[0]+h*.25,col[1]+h*.19,col[2]+h*.08});
        }
    }
}
