// Perspective CPU rasterizer. Depth, thermal and mask samples share the RGB z-test.
// One readout at a time. Linear radiance, metal Fresnel, diffuse sky and PCF key.
#include <algorithm>
#include <vector>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <omp.h>
using namespace std;
constexpr int W=1152,H=648,L=1280;
struct V {
 float x,y,z;
 V operator+(V a)const{return{x+a.x,y+a.y,z+a.z};}
 V operator-(V a)const{return{x-a.x,y-a.y,z-a.z};}
 V operator*(float a)const{return{x*a,y*a,z*a};}
 V operator*(V a)const{return{x*a.x,y*a.y,z*a.z};}
 float dot(V a)const{return x*a.x+y*a.y+z*a.z;}
 V cross(V a)const{return{y*a.z-z*a.y,z*a.x-x*a.z,x*a.y-y*a.x};}
 float len()const{return sqrtf(dot(*this));}
 V unit()const{return *this*(1.f/sqrtf(1.e-16f+dot(*this)));}
};
constexpr V white={1,1,1};
inline float sat(float v){return min(1.f,max(0.f,v));}
inline float sq(float v){return v*v;}
inline float grain_hash(int x,int y){
 uint32_t h=uint32_t(x)*747796405u+uint32_t(y)*2891336453u;
 h=((h>>(h>>28u)+4u)^h)*277803737u;return float((h>>22u)^h)*2.3283064e-10f;
}
inline float noise(float x,float y){
 int a=floorf(x),b=floorf(y);x-=a;y-=b;
 x=x*x*(3-2*x);y=y*y*(3-2*y);
 return ((1-x)*grain_hash(a,b)+x*grain_hash(a+1,b))*(1-y)+((1-x)*grain_hash(a,b+1)+x*grain_hash(a+1,b+1))*y;
}
struct Param{
 V r[3],t; float rough,metal,alpha,temp,mode,wet,dent,bruise,flex,seed; V patch,inward;
 V rot(V a)const{return {r[0].dot(a),r[1].dot(a),r[2].dot(a)};}
};
struct Point{V p,n,c;float id;V bead_anchor, bead_axis;};
static_assert(sizeof(Point) == 16 * sizeof(float));
struct Proj{V p,n,screen,shadow;};
struct Hit{float z,u,v;int tri;};
static Hit solid[H*W],liquid[H*W];
static V colors[H*W],radiance[H*W];
static float sm[L*L];
static vector<Proj> proj;
struct Bounds {float lo[2],hi[2];};
static vector<Bounds> bounds;
constexpr int batch=64;
inline V sky(V r,float rough){
 // Softbox and window lobes over a two-hemisphere kitchen environment.
 float a=sat((r.z+.12f)/(.18f+rough));
 V c=V{.141f,.105f,.07f}*(1-a)+V{.49f,.59f,.7f}*a;
 float d=rough*.67f+.028f;
 float win=sat((.46f-fabs(r.y+.19f))/d+.5f)*sat((.39f-fabs(r.z-.34f))/d+.5f)*sat(4*r.x);
 float strip=sat((.115f-fabs(r.y+.41f))/d+.5f)*sat((.61f-fabs(r.x))/d+.5f)*sat(r.z*3);
 float band=sat((.09f-fabs(r.z-.07f))/d+.5f);
 return c*(1-.8f*band)+V{1.81f,2.28f,2.79f}*win+V{3.6f,3.18f,2.51f}*strip;
}
inline float shade(V s){
 int x=s.x,y=s.y;if(x<13||x>L-14||y<13||y>L-14)return 1;
 float gap=s.z-sm[y*L+x];int radius=gap>.041f?5:gap>.012f?3:1;
 float a=0;
 for(int j=-2;j<=2;j++)for(int i=-2;i<=2;i++)
    a+=sat((sm[(y+j*radius)*L+x+i*radius]-s.z+.003f)*820);
 return .16f+a*.0336f;
}
inline uint8_t encode(float x){
 x=max(0.f,x);
 return uint8_t(255*sqrtf(sat(x*(1.47f+.17f*x)/(1.21f*x+1))));
}
// Single material-space displacement function for every triangle, including
// interior regions and interface witnesses. Returns a deformed rest sample.
inline Point deform(Point v, const Param& m, float* cfg,float* jet){
    float h=cfg[7],flow=cfg[8]/61.f,outflow=cfg[9],t=cfg[10],wake=cfg[11];
    int mode=m.mode;
    if(mode==1){
        float x=v.p.x,y=v.p.y;
        float r=sqrtf(sq(x-.1099f)+sq(y-.19158f)),rho=sqrtf(x*x+y*y);
        float rim=min(.4105f-fabs(x),.27225f-fabs(y+.00525f));
        float cap=sat(h/.0018f);
        float curl=.00135f*cap*expf(-rim*404);
        float boil=noise(102*x-4*t,98*y+5*t)-.5f;
        float wave=flow*(.0036f*boil-.0025f*expf(-r*r*5200))/(1+1400*r*r);
        float wakeZ=wake*.00062f*(noise(29*x-t,33*y+t)-.5f)*cap;
        float level=h+curl+max(-.84f*h,wave+wakeZ);
        float full=sat(cfg[48]),inner=cfg[49],bypass=sat(cfg[50]);
        float head=cfg[51],crestFlow=cfg[52];
        float fromWell=(full-1.f)*.02853f+full*max(0.f,inner-.02853f);
        // On an open throat the radial sheet spills into an annular falling
        // film. Its axial air column is open. A seated screen holds an inner
        // free surface at the volume-equivalent height over the top wires.
        float clear=bypass*(1-full);
        float innerLevel=min(h,fromWell);
        float sr=sat((rho-.032f)/.009f);
        float so=sat((rho-.041f)/.005f);
        float below=min(h,cfg[15]+.69f*head);
        float neck=min(h,max(below,innerLevel));
        float a=sr*sr*(3-2*sr),b=so*so*(3-2*so);
        float in=innerLevel+(neck-innerLevel)*a;
        float opened=-.090f+(.090f+h*.59f)*b;
        float core=in*(1-clear)+opened*clear;
        float coreSlope=(neck-innerLevel)*6*sr*(1-sr)/.009f*(1-clear)
                         +(.090f+h*.59f)*6*so*(1-so)/.005f*clear;
        float wr=sat((rho-.0514f)/.021f);
        float bd=wr*wr*(3-2*wr);
        float inlet=sat(outflow/56.f);
        float rip=inlet*.00018f*sat(h/.002f)*(noise(342*x-t*7,426*y+t*3)-.5f);
        float axial=core+(level-core)*bd+rip*(1-bd);
        float radialShift=clear*.039f*sat(1-rho/.046f);
        float ratio=1+radialShift/max(1.e-9f,rho);
        v.p={x*ratio,y*ratio,axial-h};
        float d=coreSlope*(1-bd)+(level-core)*6*wr*(1-wr)/.021f;
        V normal={-x*d/(rho+.00001f),-y*d/(rho+.00001f),1};
        // Advect short capillary waves and their slope away from impact.
        float amp=flow/(1+1350*r*r)+.011f*wake;
        normal.x+=amp*(noise(x*203-t*7,y*191+t*3)-.5f);
        normal.y+=amp*(noise(x*178+t*5,y*240-t*6)-.5f);
        if(.4105f-fabs(x)<.27225f-fabs(y+.00525f))normal.x-=copysignf(curl*380,x);
        else normal.y-=copysignf(curl*380,y+.00525f);
        v.n=normal.unit();
    }else if(mode==2){
        float a=-v.p.z/.3785f, z=a*(.4105f-h);
        float age=(sqrtf(1+19.62f*z)-1)/9.81f;
        float supply=jet[clamp(int(400*age),0,84)]/54.35f;
        float adv=(age-t)*138.f,alpha=noise(adv,4.58f)-.5f,beta=noise(adv*1.9f,9.4f)-.5f;
        float scale=sqrtf(supply)*(1+(alpha*.32f+beta*.24f)*(.2f+a));
        float twist=.38f*noise(adv*.59f,v.p.x*250);
        v.p.x=v.p.x*scale*(.94f+twist)+supply*a*(.0025f*alpha+.00076f);
        v.p.y=v.p.y*scale*(1.06f-twist)+supply*a*.0018f*beta;
        v.p.z=-z;
        v.n=(v.n+V{beta,alpha,alpha+beta}*(a*.72f+.085f)).unit();
    }else if(mode==14||mode==15){
        int idx=int((v.c.x/(mode==14?.85f:.803f)-1)*10000+.5f);
        // The solver supplied a live centre, size and volume-preserving stretch.
        // The static red channel carries the original local droplet number.
        idx=clamp(idx,0,mode==14?31:15)+(mode==14?0:32);
        const float* drop=cfg+53+5*idx;
        float stretch=drop[4],lateral=1.f/sqrtf(stretch);
        v.p=V{drop[0],drop[1],drop[2]}+
            V{v.p.x*lateral,v.p.y*lateral,v.p.z*stretch}*drop[3];
        v.n=V{v.n.x/lateral,v.n.y/lateral,v.n.z/stretch}.unit();
    }else if((mode>=3&&mode<=6)||(mode>=10&&mode<=13)){
        // The cap contact line recedes more slowly than the bead height.
        // Tangential scale squared times axial scale equals the film volume ratio.
        if (mode == 3) {
            float volume = max(0.f, m.wet) / .20f;
            float lateral = sqrtf(sqrtf(volume)), height = lateral * lateral;
            V offset = v.p - v.bead_anchor;
            V axial = v.bead_axis * offset.dot(v.bead_axis);
            v.p = v.bead_anchor + (offset - axial) * lateral + axial * height;
            V n_axial = v.bead_axis * v.n.dot(v.bead_axis);
            v.n = ((v.n - n_axial) * lateral + n_axial).unit();
        }
        V r=v.p-m.patch;
        float w=sat(1-r.dot(r)*6400.f);
        v.p=v.p+m.inward*(m.dent*w*w);
        // Inverse transpose of I - a * inward * r^T. At the maximum
        // 2.5 mm stroke, |a r| <= 0.308 throughout the 12.5 mm patch.
        const float a=25600.f*m.dent*w;
        v.n=v.n+r*((a*m.inward.dot(v.n))/(1.f-a*m.inward.dot(r)));
        // Follow with the same flex shear applied to the displaced point.
        const float h=sat(1-v.p.z*92);
        if(h>0.f && h<1.f) v.n.z+=184.f*m.flex*h*v.n.x;
        v.n=v.n.unit();
        v.p.x+=m.flex*sq(h);
    }
    return v;
}
extern "C" void deform_all(Point* in,int nv,Param* pars,float* cfg,float* jet,V* result){
    for(int i=0;i<nv;i++){
        auto v=deform(in[i],pars[int(in[i].id)],cfg,jet);
        result[2*i]=v.p; result[2*i+1]=v.n;
    }
}
// Reuse exactly the same field. Each dynamic USD region gets contiguous points
// and normals so publishing one need not allocate two more strided arrays.
extern "C" void station_regions(Point* in,Param* pars,float* cfg,float* jet,
                               const int* bounds,int regions,V* dst){
    for(int r=0;r<regions;r++){
        int k=bounds[r*3],start=bounds[r*3+1],n=bounds[r*3+2];
        V* points=dst;
        V* normals=points+n;
        for(int j=0;j<n;j++){
            auto v=deform(in[start+j],pars[k],cfg,jet);
            points[j]=v.p;
            normals[j]=v.n;
        }
        dst+=2*n;
    }
}
extern "C" void station_changes(const V* now,const V* previous,const int* bounds,
                                 int regions,unsigned char* updates){
    for(int i=0;i<regions;i++){
        int n=2*bounds[i*3+2];
        updates[i]=memcmp(now,previous,n*sizeof(V))!=0;
        now+=n;
        previous+=n;
    }
}
extern "C" void render(Point* in,int nv,int* faces,int nf,Param* pars,float* camera,float* jet,
 unsigned char* rgb,uint16_t* temp,uint16_t* mask,float* depth,uint16_t* full){
 const V eye=*(V*)camera,at=*(V*)(camera+3),front=(at-eye).unit(),right=front.cross({0,0,1}).unit(),up=right.cross(front);
 const V light=V{.49f,-.41f,1.f}.unit(),rx=light.cross({0,0,1}).unit(),ry=light.cross(rx);
 const float focus=W*(at-eye).len()/camera[6],h=camera[7],flow=camera[8]/61.f,outflow=camera[9]/2600.f,t=camera[10];
 proj.resize(nv);bounds.resize((nf+batch-1)/batch);
 #pragma omp parallel num_threads(12)
 {
 #pragma omp for nowait
 for(int i=0;i<H*W;i++)solid[i]=liquid[i]={20,0,0,-1};
 #pragma omp for nowait
 for(int i=0;i<L*L;i++)sm[i]=20;
 #pragma omp for schedule(dynamic,2048)
 for(int i=0;i<nv;i++){
    auto v=in[i];auto& q=proj[i];auto &m=pars[int(v.id)];int mode=m.mode;
    v=deform(v,m,camera,jet);
    q.p=m.rot(v.p)+m.t;q.n=m.rot(v.n);
    V p=q.p-eye;float z=p.dot(front);
    q.screen={W*.5f+focus*p.dot(right)/z,H*.5f-focus*p.dot(up)/z,1.f/z};
    p=q.p-V{.84f,.285f,.88f};
    q.shadow={L*.5f+810*p.dot(rx),L*.5f+810*p.dot(ry),2-p.dot(light)};
 }
 // Conservative bounds on small contiguous runs of triangles allow the strip
 // workers to skip spans outside a band. Neither topology nor sampling changes.
 #pragma omp for
 for(int k=0;k<(int)bounds.size();k++){
    Bounds b={{1e30f,1e30f},{-1e30f,-1e30f}};
    int end=min(3*nf,3*(k+1)*batch);
    for(int j=3*k*batch;j<end;j++){
        auto &v=proj[faces[j]];
        b.lo[0]=min(b.lo[0],v.screen.y);b.hi[0]=max(b.hi[0],v.screen.y);
        b.lo[1]=min(b.lo[1],v.shadow.y);b.hi[1]=max(b.hi[1],v.shadow.y);
    }
    bounds[k]=b;
 }
 // Divide the image into nonoverlapping strips; no racing writes to the visibility buffers.
 #pragma omp for schedule(dynamic,1)
 for(int pass=0;pass<32;pass++){
    bool shadow=pass>=16;int width=shadow?L:W,height=shadow?L:H;
    int lo=height*(pass%16)/16,hi=height*(pass%16+1)/16;
    for(int block=0;block<(int)bounds.size();block++){
      if(bounds[block].lo[shadow]>=hi||bounds[block].hi[shadow]<lo)continue;
      for(int k=block*batch;k<min(nf,(block+1)*batch);k++){
        int *ii=faces+3*k;auto& A=proj[ii[0]];auto& B=proj[ii[1]];auto& C=proj[ii[2]];
        V a=shadow?A.shadow:A.screen,b=shadow?B.shadow:B.screen,c=shadow?C.shadow:C.screen;
        float ym=min(a.y,min(b.y,c.y)),yx=max(a.y,max(b.y,c.y));
        if(ym>=hi||yx<lo||min(a.z,min(b.z,c.z))<=0)continue;
        int u=max(lo,int(ceilf(ym))),v=min(hi-1,int(floorf(yx)));
        int l=max(0,int(ceilf(min(a.x,min(b.x,c.x))))),r=min(width-1,int(floorf(max(a.x,max(b.x,c.x)))));
        if(r<l||v<u)continue;
        float mode=pars[int(in[ii[0]].id)].mode;
        bool water=mode==1||mode==2||mode==14||mode==15;
        if(shadow&&water)continue;
        Hit* dst=water?liquid:solid;
        V e=b-a,f=c-a;float den=e.x*f.y-f.x*e.y;
        if(fabs(den)<1.e-7f)continue;
        den=1/den;
        for(int y=u;y<=v;y++){
            float dy=y-a.y;
            int Lx=l,Rx=r;
            if(r-l>28){
                // Scan only the covered span of long thin geometry.
                float low=1e12f,high=-1e12f;
                auto span=[&](V x,V z){
                    if(y>=min(x.y,z.y)&&y<=max(x.y,z.y)&&fabs(z.y-x.y)>1e-8f){
                        float q=x.x+(y-x.y)*(z.x-x.x)/(z.y-x.y);
                        low=min(low,q);high=max(high,q);
                    }
                };
                span(a,b);span(b,c);span(c,a);
                if(low<high){Lx=max(l,(int)low-1);Rx=min(r,(int)high+1);}
            }
            for(int x=Lx;x<=Rx;x++){
                float dx=x-a.x;
                float i=(dx*f.y-dy*f.x)*den,j=(dy*e.x-dx*e.y)*den;
                if(i<0||j<0||i+j>1.000001f)continue;
                int s=y*width+x;float z=a.z+i*e.z+j*f.z;
                if(shadow){sm[s]=min(sm[s],z);continue;}
                z=1/z;
                if(z<dst[s].z)dst[s]={z,i*b.z*z,j*c.z*z,k};
            }
        }
      }
    }
 }
 #pragma omp for schedule(dynamic,2304)
 for(int s=0;s<H*W;s++){
    Hit hit=solid[s];int x=s%W,y=s/W;
    if(hit.tri<0){colors[s]={.075f,.061f,.047f};continue;}
    int* ii=faces+3*hit.tri;
    int a=ii[0],b=ii[1],c=ii[2];auto &m=pars[int(in[a].id)];
    float i=1-hit.u-hit.v,j=hit.u,k=hit.v;
    auto blend=[&](V u,V v,V w){return u*i+v*j+w*k;};
    auto A=proj[a],B=proj[b],C=proj[c];
    V p=blend(A.p,B.p,C.p),n=blend(A.n,B.n,C.n).unit(),eyeDir=(eye-p).unit();
    if(n.dot(eyeDir)<0)n=n*(-1);
    V base=blend(in[a].c,in[b].c,in[c].c),local=blend(in[a].p,in[b].p,in[c].p);
    float rough=m.rough,metal=m.metal;
    int mode=m.mode;
    float u=local.x*1000+m.seed*83+local.z*402,v=local.y*1000+local.z*715;
    float grain=grain_hash(int(u*7),int(v*7))-.5f;
    if(mode==4||mode==5||mode==6||mode==10||mode==11||mode==12||mode==13){
        float spot=noise(u*.72f,v*.72f),fiber=noise((local.x-local.y)*4600,local.z*178);
        float speck=noise(u*4,v*4);
        float bruise=sat((noise(u*.34f,v*.34f)-.68f)*3.6f)*sat((spot-.42f)*3);
        float L=.98f+.156f*(speck-.5f)+.138f*grain+.094f*(spot-.5f);
        if(mode==5||mode==13)L+=.42f*(fiber-.5f);
        if(mode==12)L*=.71f+.32f*spot;
        float skin=noise(u*.25f,v*.256f);
        float gloss=sat(m.wet*11.f+.21f+skin*.55f);
        L*=.92f+.11f*skin+.086f*noise(u*.089f,v*.071f);
        if(mode==6)L+=.31f*(speck-.5f);
        base=base*L*(white-V{.25f,.44f,.63f}*(bruise+m.bruise));
        rough=max(.092f,rough-.225f*gloss+.13f*grain);
        n=(n+V{grain,speck-.5f,spot-.5f}*.115f).unit();
    }else if(mode==9){
        float a=noise(u*.093f,v*.095f);
        base=base*(.921f+.15f*a+.11f*grain-.22f*sat((a-.78f)*7));
    }else if(mode==16||mode==17||mode==18||mode==20){
        float a=noise(u*.15f,v*.19f);
        float pore=noise(u*1.83f,v*2.29f);
        float pulp=noise(u*1.4f,v*.82f);
        base=base*(.958f+.103f*a+.075f*grain);
        if(mode==17)base=base*(.926f+.197f*pulp+.12f*grain);
        if(mode==18)base=base*(.9f+.22f*pore-.36f*sat((pore-.65f)*5));
        n=(n+V{grain,a-.5f,pore-.5f}*(mode==18?.36f:mode==17?.13f:.024f)).unit();
        rough+=.048f*grain;
    }else if(mode==8||mode==7||mode==19){
        base=base*(1+.085f*grain+(mode==7?.53f*(noise(2*u,v*3)-.5f):.067f*(noise(u*.33f,v*15)-.5f)));
        float patch=noise(u*.081f,v*.135f);
        rough=max(.085f,rough+grain*.084f-.119f*m.wet*sat(2*patch-.28f));
        if(mode==7){
            base=base*V{.81f,1.14f,.71f}*(.72f+.59f*patch);
            rough=.19f+.13f*patch;
        }
        n=(n+V{grain,patch-.5f,noise(u*.11f,v*4)-.5f}*(mode==7?.17f:.047f)).unit();
    }
    float ndv=sat(n.dot(eyeDir)),ndl=sat(n.dot(light));
    float sf=shade(blend(A.shadow,B.shadow,C.shadow));
    float ao=0;
    // Depth obscurance in two rings, scaled at the focal plane.
    {
      for(int off:{-5,5,-5*W,5*W,-15*W+12,-15*W-12,15*W-12,15*W+12}){
        float d=hit.z-solid[clamp(s+off,0,H*W-1)].z;
        ao+=sat((d-.001f)*350)*sat(1-d*12);
      }
    }
    ao=1-ao*.082f;
    if(mode==8||mode==19||mode==4||mode==5||mode==10||mode==12){
        float close=0;
        for(int off:{-2,2,-2*W,2*W}){
            float d=hit.z-solid[clamp(s+off,0,H*W-1)].z;
            close+=sat((d-.00035f)*950)*sat(1-d*91);
        }
        ao*=1-.082f*close;
    }
    float f=.04f+.96f*sq(sq(1-ndv))*(1-ndv);
    V reflection=sky(n*(2*ndv)-eyeDir,rough);
    V F=base*metal+white*((1-metal)*f);
    float a2=sq(sq(rough)+.021f),nh=sat(n.dot((eyeDir+light).unit()));
    float spec=a2/(.00015f+sq(1+(a2-1)*nh*nh));
    V lit=V{.376f,.401f,.428f}*(.94f+.32f*n.z)+V{1.f,.932f,.801f}*(.664f*ndl*sf);
    // Occlusion on steel by nearby overhanging tissue. Parameter block 0
    // points at eight live cap centres in the camera array.
    if((mode==8||mode==19)&&p.x>.867f&&p.x<1.115f&&p.z>.924f&&p.z<.998f){
        float occ=0;
        for(int q=16;q<48;q+=4){
            V c=*(V*)(camera+q);
            float d2=(p-c).dot(p-c);
            occ+=sq(sat(1-d2*camera[q+3]));
        }
        ao*=1-.79f*sat(occ);
    }
    V color=(base*lit*((1-metal)*(1-f))+F*(reflection*(.47f+.25f*sf)+white*(min(29.f,spec)*.13f*sf*ndl)))*ao;
    if(mode==3)color=reflection*(.10f+.78f*f)+V{.75f,.578f,.391f}*(.38f+.64f*ndl)*(1-f)+white*(min(1.38f,spec*.19f)*sf);
    if(mode==4||mode==5||mode==7||mode==10){
        float back=sat(n.dot(V{-.85f,.21f,.48f}));
        float wet=mode==7?.74f:sat(.38f+m.wet*15);
        color=color+V{1.0f,.897f,.78f}*(.117f*back*ao)+reflection*(wet*(.042f+.26f*sq(1-ndv))*sf);
    }
    colors[s]=color;
 }
 #pragma omp for schedule(dynamic,2304)
 for(int s=0;s<H*W;s++){
    int x=s%W,y=s/W;
    V col=colors[s];Hit hit=solid[s];
    if(liquid[s].z<hit.z){
        hit=liquid[s];int *ii=faces+3*hit.tri;
        auto A=proj[ii[0]],B=proj[ii[1]],C=proj[ii[2]];
        V n=(A.n*(1-hit.u-hit.v)+B.n*hit.u+C.n*hit.v).unit();
        V p=A.p*(1-hit.u-hit.v)+B.p*hit.u+C.p*hit.v;
        V v=(eye-p).unit();if(n.dot(v)<0)n=n*(-1);
        float d=n.dot(v),a=1-d;V r=n*(2*d)-v;
        bool stream=pars[int(in[ii[0]].id)].mode==2;
        float distance=min(.15f,solid[s].z-hit.z);
        float radial=sqrtf(sq(p.x-.8299f)+sq(p.y-.47358f));
        float edge=min(.4105f-fabs(p.x-.72f),.27225f-fabs(p.y-.27675f));
        stream=pars[int(in[ii[0]].id)].mode!=1;
        float churn=flow/(1+1200*radial*radial);
        float wx=noise(91*p.x-6*t,127*p.y+3*t)-.5f,wy=noise(77*p.x+3*t,95*p.y+4*t)-.5f;
        float amp=.84f*churn+.072f*camera[11]*sat(h*300);
        if(!stream)n=(n+V{wx,wy,0}*amp).unit();
        else n=(n+V{wx,wy,0}*.24f).unit();
        r=n*(2*n.dot(v))-v;
        float scale=stream?4:min(38.f,focus*distance*.29f/hit.z);
        int u=clamp(x+int(scale*n.dot(right)),0,W-1),w=clamp(y-int(scale*n.dot(up)),0,H-1);
        int si=w*W+u;
        V bg=solid[si].z>hit.z&&abs(solid[si].z-solid[s].z)<.008f?colors[si]:col;
        float f=stream?.41f+.55f*a:.085f+.83f*sq(sq(a))*a;
        V transmission=white-V{.63f,.35f,.21f}*sat(distance*12);
        col=bg*transmission*(1-f)+sky(r,.075f)*f;
        col=col+white*(.75f*sat((light.dot(r)-.993f)*142));
        if(!stream){
            float cap=sat(h*65);
            float rim=sat(1.f-fabs(edge-.002f)*360)*cap;
            float fr=sat((.012f-radial)*109)*flow;
            float crest=fr*grain_hash(int(p.x*2500),int(3000*p.y+t*284));
            float meniscus=sat(1-distance*710)*cap;
            col=col*(1-.31f*rim-.12f*meniscus)+V{.85f,.93f,1}*(.25f*rim+.79f*crest+.082f*churn+.08f*meniscus);
        }
        if(stream)col=col+white*(.146f+.21f*noise(p.z*652-t*846,p.x*1230));
    }
    radiance[s]=col;
 }
 // Finite optical footprint on high-contrast edges, in linear light.
 #pragma omp for schedule(dynamic,2304)
 for(int s=0;s<H*W;s++){
    int x=s%W,y=s/W;
    Hit hit=liquid[s].z<solid[s].z?liquid[s]:solid[s];
    V col=radiance[s];
    if(x>0&&x<W-1&&y>0&&y<H-1){
        V sum=radiance[s-1]+radiance[s+1]+radiance[s-W]+radiance[s+W];
        float k=sat(fabs(sum.y-4*col.y)*2.6f);
        col=col*(1-.48f*k)+sum*(.12f*k);
    }
    int id=hit.tri<0?0:int(in[faces[hit.tri*3]].id);
    full[s]=id;
    if(x%4==2&&y%4==2){
        int z=y/4*(W/4)+x/4;
        temp[z]=id?int(27315.5f+100*pars[id].temp):0;
        mask[z]=id;depth[z]=id?hit.z:0;
    }
    rgb[3*s]=encode(col.x);rgb[3*s+1]=encode(col.y);rgb[3*s+2]=encode(col.z);
 }
}
}

extern "C" void rgb24(const unsigned char* __restrict src, unsigned char* __restrict out){
    for(int i=0;i<H*W;i++)
        for(int k=0;k<3;k++)out[3*i+k]=src[4*i+k];
}
