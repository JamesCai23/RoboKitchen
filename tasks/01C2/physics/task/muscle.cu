// close90 muscle and wet film evaluated in the current material coordinates.
// One datum for every original ring sample. CPU instantiation for geometric
// regression only. Dynamic inputs are the solver's post-step state.
#include <cmath>
#include <cstring>
#ifdef __CUDACC__
#include <cuda_runtime.h>
#define D __device__
#define CHECK(call) {auto rc=(call);if(rc!=cudaSuccess)return int(rc);}
template<class F> __global__ void kernel(int n,F f){int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<n)f(i);}
static thread_local cudaStream_t work_stream;
template<class F> void each(int n,F f){kernel<<<(n+127)/128,128,0,work_stream>>>(n,f);}
#else
#define D
template<class F> void each(int n,F f){for(int i=0;i<n;i++)f(i);}
#endif
constexpr int N=20, W=108, H=55, E=23, L=H+2*E, A=W*H, B=W*L, M=N*B;
struct V{
 float x,y,z;
 D V operator+(V b)const{return {x+b.x,y+b.y,z+b.z};}
 D V operator-(V b)const{return {x-b.x,y-b.y,z-b.z};}
 D V operator*(float t)const{return {x*t,y*t,z*t};}
 D float dot(V b)const{return x*b.x+y*b.y+z*b.z;}
 D V cross(V b)const{return {y*b.z-z*b.y,z*b.x-x*b.z,x*b.y-y*b.x};}
};
D V blend(V a,V b,float t){return a+(b-a)*t;}
D float sq(float x){return x*x;}
D float sat(float x){return fminf(1,fmaxf(0,x));}
D int plus(int i){return i%W==W-1?i-W+1:i+1;}
D int minus(int i){return i%W?i-1:i+W-1;}
D float field(V q,float seed,float scale){
 float x=q.x/scale,y=q.y/scale,z=q.z/scale;
 return .43f*sinf(x+1.24f*y-.74f*z+seed+.75f*cosf(y+z))+
        .34f*cosf(1.42f*x-.7f*y+z-seed)+.23f*sinf(.72f*x-.42f*y-1.65f*z+seed*3+.61f*sinf(1.4f*x));
}
struct Basis {float y,z,d,lo,slant,bend,lift,u,shear,tilt,tear,cleave,tissue,noise,fascia,tint,stain,shade,film,co,si,grain,fibril,dome,ragged;};
struct Driver {float grams,length,set,bottom,skin,core,coat,brown,wet,load,bath,level,target; V vertical; float height; V rx,ry,rz,offset;};
struct Params {float scale,base,low,high,rawlow,rawhigh,width; V left,right;};
struct Layer {float area,base,inset,curd,fine,up;V n;};
struct Part {double vol,original,weight;float low,high,rawlow,rawhigh;};
struct Report {float ml,peak,cover;};
struct Output {V p[2*M],c[2*M];float t[2*M];Report report[N];V normal[2*M];};
struct Store {
 Basis basis[A*N];Driver drv[N];Params g[N];
 V ref[M],relax[M],tmp[M],sm[M],q[M],col[M],soft[M];
 Layer layer[M];Part part[N*L]; Output out;
};
template<int rows, int rad, bool vertical>
D V blur(const V *src,int i,float sigma){
 V sum={};float w=0;
 for(int k=-rad;k<=rad;k++){
   int r=i/W%rows;int b=r+k;
   int j=vertical ? i+W*((b<0?0:b>=rows?rows-1:b)-r) : i-i%W+(i%W+k+W)%W;
   float f=expf(-.5f*k*k/(sigma*sigma));sum=sum+src[j]*f;w+=f;
 }
 return sum*(1/w);
}
D double section(V a,V b){return (double)a.y*b.z-(double)a.z*b.y;}
D double triangle(V a,V b,V c){return a.dot((b-a).cross(c-a));}
D V centre(V *p){V c={};for(int i=0;i<W;i++)c=c+p[i];return c*(1.f/W);}
D void write(Store *s,int i,V q,V c,float t){
 auto d=s->drv[(i%M)/B];
 s->out.p[i]=V{d.rx.dot(q),d.ry.dot(q),d.rz.dot(q)}+d.offset;
 s->out.c[i]=V{fminf(1,fmaxf(.002f,c.x)),fminf(1,fmaxf(.002f,c.y)),fminf(1,fmaxf(.002f,c.z))};
 s->out.t[i]=t;
}
extern "C" int init_shape(Store **ptr,Basis *basis){
#ifdef __CUDACC__
 CHECK(cudaMalloc(ptr,sizeof(Store)))
 CHECK(cudaMemcpy((*ptr)->basis,basis,sizeof(Basis)*A*N,cudaMemcpyHostToDevice))
#else
 *ptr=new Store();memcpy((*ptr)->basis,basis,sizeof(Basis)*A*N);
#endif
 return 0;
}
// A nonblocking stream orders the tissue kernels and copies independently
// of Kit. Both output slots remain alive until their sensor fences retire.
extern "C" int output_slots(Output **slots){
#ifdef __CUDACC__
 CHECK(cudaMallocHost((void**)slots,2*sizeof(Output)))
#else
 *slots=new Output[2];
#endif
 return 0;
}
extern "C" int release_shape(Store *s,Output *slots){
#ifdef __CUDACC__
 CHECK(cudaFree(s))
 CHECK(cudaFreeHost(slots))
#else
 delete s;delete[] slots;
#endif
 return 0;
}
extern "C" int finish_shape(){
#ifdef __CUDACC__
 CHECK(cudaStreamSynchronize(work_stream))
#endif
 return 0;
}
extern "C" int evaluate(Store *s,Driver *input,Output *result,int wet){
#ifdef __CUDACC__
 if(!work_stream) {CHECK(cudaStreamCreateWithFlags(&work_stream,cudaStreamNonBlocking))}
 CHECK(cudaMemcpyAsync(s->drv,input,N*sizeof(Driver),cudaMemcpyHostToDevice,work_stream))
#else
 memcpy(s->drv,input,N*sizeof(Driver));
#endif
 each(N*A,[=] D (int i){
    auto b=s->basis[i];float u=1+s->drv[i/A].set*b.d;
    float y=b.y*u;
    s->tmp[i]=V{0,y,fmaxf(b.z*u,b.lo)+y*b.slant};
 });
 each(N*H,[=] D (int r){
    double a=0;
    for(int i=r*W;i<(r+1)*W;i++)a+=section(s->tmp[i],s->tmp[plus(i)]);
    s->part[r].original=a*(r%H==0||r%H==H-1?.5:1.);
 });
 each(N,[=] D (int j){
    auto d=s->drv[j];double a=0;
    for(int i=0;i<H;i++)a+=s->part[j*H+i].original;
    s->g[j].scale=sqrt(d.grams*1.e-6*(H-1)/(1.055*a*d.length));
 });
 each(N*H,[=] D (int r){
    float z=1;
    for(int i=r*W;i<(r+1)*W;i++)z=fminf(z,s->g[r/H].scale*s->tmp[i].z+s->basis[i].lift);
    s->part[r].low=z;
 });
 each(N,[=] D (int j){
    float z=1;for(int i=0;i<H;i++)z=fminf(z,s->part[j*H+i].low);s->g[j].base=z;
 });
 each(N*A,[=] D (int m){
    int j=m/A,i=j*B+E*W+m%A;auto b=s->basis[m];auto d=s->drv[j];auto g=s->g[j];
    V p=s->tmp[m]*g.scale;
    p.x=d.length*b.u+p.y*b.shear+p.z*b.tilt+b.tear+d.set*b.cleave;
    p.y+=b.bend;p.z+=b.lift-g.base;
    float T=d.bottom+(d.skin-d.bottom)*b.tissue+.46f*b.noise*sat(d.set+d.brown);
    V c=blend({.719,.267,.205},{.783,.586,.365},fmaxf(d.set,sat((T-43)/27)));
    c=blend(c,{.973,.773,.63},b.fascia)*b.tint;
    c=blend(c,{.46,.284,.096},sat(d.coat*(.46f+.28f*b.noise)*(1-.66f*d.set)));
    c=blend(c,{.32,.11,.033},d.brown*b.stain)*(1+d.set*b.shade);
    float film=d.wet*b.film;
    c=blend(c,{.824,.675,.401},film);p.y+=.00048f*film*b.co;p.z+=.00048f*film*b.si;
    s->ref[i]=p;s->col[i]=c;s->out.t[i]=T;
 });
 each(N,[=] D (int j){
    s->g[j].left=centre(s->ref+j*B+E*W);s->g[j].right=centre(s->ref+j*B+(E+H-1)*W);
 });
 each(N*2*E*W,[=] D (int m){
    int j=m/(2*E*W),r=m/W%(2*E);bool left=r<E;
    int i=j*B+(left?r:r+H)*W+m%W,edge=j*B+(left?E:E+H-1)*W+m%W;
    auto d=s->drv[j];auto b=s->basis[j*A+(left?0:H-1)*W+m%W];
    float t=(left?r:2*E-1-r)/float(E);
    V q=blend(left?s->g[j].left:s->g[j].right,s->ref[edge],t);
    float y=q.y*590,z=q.z*610;
    float bundles=sinf(y+cosf(z)+j)*cosf(.74f*z+.37f*sinf(y*1.3f));
    float fibres=sinf(2.14f*y+cosf(2*z+j))*sinf(1.38f*z+sinf(1.53f*y+j));
    q.x+=t*(1-t)*(.0039f*bundles+.0013f*b.grain+d.set*(.0042f*fibres+.0047f*b.fibril));
    float T=d.core*(1-t)+s->out.t[edge]*t;
    V c=blend({.635,.189,.144},{.79,.607,.387},fmaxf(d.set,sat((T-44)/25)));
    c=c*(1+.14f*bundles+.089f*cosf(2*y-z+j)+.079f*t*b.grain+.14f*d.set*fibres);
    c=blend(c,{.824,.675,.401},d.wet*(.25f+.12f*bundles+.27f*t*t));
    s->ref[i]=q;s->col[i]=blend(c,s->col[edge],powf(t,9));s->out.t[i]=T;
 });
 if(wet){
   each(N*A,[=] D (int i){
     int j=i/A;s->tmp[i]=blur<H,3,true>(s->ref+j*B+E*W,i%A,.70f);
   });
   each(N*A,[=] D (int i){s->relax[i]=blur<H,7,false>(s->tmp,i,1.75f);});
   each(N*H,[=] D (int r){
     V c=centre(s->relax+r*W);double a=0;
     for(int i=r*W;i<(r+1)*W;i++)a+=section(s->relax[i],s->relax[plus(i)]);
     // The raw film expands the section before relaxation.
     double original=0;int t=r/H*B+(r%H+E)*W;
     for(int i=t;i<t+W;i++)original+=section(s->ref[i],s->ref[plus(i)]);
     float scale=sqrt(original/a);
     s->tmp[r]=V{scale,c.y,c.z};
   });
   each(N*A,[=] D (int m){
     int j=m/A;auto b=s->basis[m];auto c=s->tmp[m/W];V q=s->relax[m];
     q.y=c.y+(q.y-c.y)*c.x;q.z=c.z+(q.z-c.z)*c.x;
     float fold=field(q,1.87f*j+2,.0018f),u=b.u;
     float dome=.087f*field(q,3.73f*j+.2f,.0038f)+.034f*fold+b.dome;
     q.y+=(q.y-c.y)*dome;q.z+=(q.z-c.z)*dome;
     q.x+=-.00072f*u*sq(sq(sq(u)))+powf(fabsf(u),5)*(.00128f*b.ragged+.00094f*fold+(.175f+.12f*cosf(j))*q.y);
     q.y+=.00285f*cosf(3.3f*u+j*4.7f);q.z+=.00082f*sinf(5.6f*u+2.7f*j)+.0003f*b.ragged;
     s->sm[j*B+E*W+m%A]=q;
   });
   each(N,[=] D (int j){
     s->g[j].left=centre(s->sm+j*B+E*W);s->g[j].right=centre(s->sm+j*B+(E+H-1)*W);
   });
   each(N*2*E*W,[=] D (int m){
     int j=m/(2*E*W),r=m/W%(2*E);bool left=r<E;
     int i=j*B+(left?r:r+H)*W+m%W,edge=j*B+(left?E:E+H-1)*W+m%W;
     float t=(left?r:2*E-1-r)/float(E);
     V q=blend(left?s->g[j].left:s->g[j].right,s->sm[edge],t);
     float y=q.y*600,z=q.z*610;
     float bundle=sinf(y+.65f*cosf(z+j))*cosf(.78f*z+.32f*sinf(y));
     q.x+=(left?-1:1)*sqrtf(1-t*t)*(.00104f+.00079f*bundle+.00033f*sinf(2.9f*y+z));
     s->sm[i]=q;
   });
   each(M,[=] D (int i){s->tmp[i]=blur<L,2,true>(s->sm,i,.49f);});
   each(M,[=] D (int i){s->sm[i]=blur<L,3,false>(s->tmp,i,.67f);});
   each(N*2,[=] D (int m){
     int i=(m/2)*B+(m%2)*(L-1)*W;V p=centre(s->sm+i),c=centre(s->col+i);
     if(s->drv[m/2].wet>.01f)for(int k=i;k<i+W;k++){s->sm[k]=p;s->col[k]=c;}
   });
   each(N*L,[=] D (int r){
     float low=1;for(int i=r*W;i<(r+1)*W;i++)low=fminf(low,s->sm[i].z);
     s->part[r].low=low;
   });
   each(N,[=] D (int j){
     float low=1;for(int r=j*L;r<(j+1)*L;r++)low=fminf(low,s->part[r].low);
     s->g[j].low=low;
   });
   each(M,[=] D (int i){
     V q=s->sm[i];q.z-=s->g[i/B].low;s->q[i]=blend(s->ref[i],q,s->drv[i/B].load);
   });
   each(N*L,[=] D (int r){
     Part v={};v.low=v.rawlow=1;v.high=v.rawhigh=-1;
     for(int i=r*W;i<(r+1)*W;i++){
       auto p=s->q;auto a=s->ref;
       v.low=fminf(v.low,p[i].z);v.high=fmaxf(v.high,p[i].z);
       v.rawlow=fminf(v.rawlow,a[i].z);v.rawhigh=fmaxf(v.rawhigh,a[i].z);
       if(r%L==L-1)continue;
       int k=plus(i);
       v.vol+=triangle(p[i],p[k],p[i+W])+triangle(p[k],p[k+W],p[i+W]);
       v.original+=triangle(a[i],a[k],a[i+W])+triangle(a[k],a[k+W],a[i+W]);
     }
     s->part[r]=v;
   });
   each(N,[=] D (int j){
     auto &g=s->g[j];g.low=g.rawlow=1;g.high=g.rawhigh=-1;double a=0,b=0;
     for(int r=j*L;r<(j+1)*L;r++){
       auto v=s->part[r];a+=v.original;b+=v.vol;
       g.low=fminf(g.low,v.low);g.high=fmaxf(g.high,v.high);
       g.rawlow=fminf(g.rawlow,v.rawlow);g.rawhigh=fmaxf(g.rawhigh,v.rawhigh);
     }
     g.scale=(g.rawhigh-g.rawlow)/(g.high-g.low);g.width=fabs(a/b)/g.scale;
   });
   each(M,[=] D (int i){
     auto g=s->g[i/B];auto &q=s->q[i];q.z=(q.z-g.low)*g.scale+g.rawlow;q.y*=g.width;
     s->tmp[i]=blur<L,2,true>(s->col,i,.57f);
   });
   each(M,[=] D (int i){
     s->soft[i]=blur<L,3,false>(s->tmp,i,.83f);s->relax[i]=blur<L,8,true>(s->q,i,2);
   });
   each(M,[=] D (int i){
     int j=i/B,r=i/W%L;auto d=s->drv[j];if(d.wet<=.01f)return;
     V q=s->q[i],c=s->soft[i];
     float petals=field(q,.7f+1.54f*j,.0024f),grain=field(q,j+2.3f,.00071f);
     float phase=1180*q.y+1620*q.z+.73f*sinf(230*q.x+j)+.41f*cosf(370*q.y-210*q.z+j);
     float fibre=sinf(phase)+.61f*sinf(2.53f*phase+.74f*cosf(470*q.x+j));
     float cleft=sat((fibre-.69f)*1.63f)*sat(.58f+1.13f*petals);
     V meat=V{c.x*.985f,c.y*.838f,c.z*.642f}*(1+.148f*petals+.084f*grain+.067f*fibre-.22f*cleft);
     meat=blend(meat,{.345,.151,.048},fminf(.46f,sat((.29f+.31f*petals+.16f*grain)*d.brown)));
     meat=blend(meat,{.924,.752,.511},.16f*sat(-fibre)*sat(1.1f+grain));
     s->col[i]=blend(s->col[i],meat,d.load);
     V dx=(s->q[plus(i)]-s->q[minus(i)])*.5f;
     V dy=(s->q[i+(r==L-1?0:W)]-s->q[i-(r?W:0)])*(r&&r!=L-1?.5f:1.f);
     V n=dx.cross(dy);float area=sqrtf(n.dot(n));n=n*(1/fmaxf(1.e-13f,area));
     if(!r)n={-1,0,0};else if(r==L-1)n={1,0,0};
     float up=n.dot(d.vertical),z=q.dot(d.vertical)+d.height;
     float pool=(blur<L,12,false>(s->relax,i,3)-q).dot(n);
     float island=field(q,4.1f*j+.81f,.00355f),curd=field(q,2.9f*j+.5f,.00126f),fine=field(q,5.3f*j+1.3f,.00059f);
     float lip=d.level<0?0:expf(-sq((z-d.level-.0012f)/.0016f));
     float exposed=d.level<0?1:sat((z-d.level+.0005f)/.0015f);
     float wetting=.041f+.34f*up+.66f*island+.26f*curd+.73f*lip+
       .35f*fmaxf(-.5f,fminf(1,pool/.00046f))-.32f*(1-d.wet);
     float mask=sat((wetting+.07f)/.37f)*exposed;mask=mask*mask*(3-2*mask);
     float depth=mask*(.24f+.40f*fmaxf(0,wetting)+.11f*curd+.055f*fine+.38f*expf(-sq((wetting-.31f)/.113f)));
     s->layer[i]=Layer{area,depth,.00009f*(1-mask),curd,fine,up,n};
   });
   for(int it=0;it<=5;it++){
     each(N*L,[=] D (int r){
       int j=r/L;if(s->drv[j].wet<=.01f)return;
       float a=0,up=0,covered=0,peak=0;
       for(int i=r*W;i<(r+1)*W;i++){
          auto l=s->layer[i];float depth=it?fminf(.00135f,s->g[j].scale*l.base):l.base;
          peak=fmaxf(peak,depth);
          float h=it?fmaxf(0,depth-l.inset):depth;
          a+=h*l.area;
          if(l.up>.35f){up+=l.area;if(h>0)covered+=l.area;}
       }
       s->part[r].weight=a;s->part[r].high=peak;
       s->part[r].vol=covered;s->part[r].original=up;
     });
     each(N,[=] D (int j){
       if(s->drv[j].wet<=.01f)return;
       double a=0,up=0,cov=0;float peak=0;
       for(int r=j*L;r<(j+1)*L;r++){
          Part v=s->part[r];a+=v.weight;up+=v.original;cov+=v.vol;peak=fmaxf(peak,v.high);
       }
       float fac=s->drv[j].target*1.e-6/fmax(1.e-14,a);
       if(!it)s->g[j].scale=fac;
       else if(it<5)s->g[j].scale*=fminf(1.6f,fac);
       else s->out.report[j]=Report{float(a*1.e6),peak*1000,float(cov/fmax(1.e-12,up))};
     });
   }
 }
 each(M,[=] D (int i){
   int j=i/B;auto d=s->drv[j];float T=s->out.t[i];
   V p=d.wet>.01f?s->q[i]:s->ref[i],c=s->col[i];write(s,i,p,c,T);
   if(d.wet<=.01f)return;
   Layer l=s->layer[i];float z=fminf(.00135f,s->g[j].scale*l.base)-l.inset;
   float cover=1-expf(-fmaxf(0,z)/.00041f);
   V cream=blend({.695,.377,.092},{.938,.724,.312},sat(.35f+.54f*cover+.19f*l.curd+.12f*l.fine));
   cream=cream*(1+.042f*l.curd+.034f*l.fine-.31f*sat((l.fine-.64f)*4));
   write(s,M+i,p+l.n*z,blend(c,cream,cover*.82f),T+(d.bath-T)*cover*.63f);
 });
 // The dense ring patch has six incident triangles per interior
 // vertex. Gather their unnormalised area vectors on the device.
 each(wet?2*M:M,[=] D (int i){
    if(i>=M && s->drv[(i-M)/B].wet<=.01f)return;
    V *p=s->out.p;
    int l=minus(i),r=plus(i),row=(i/W)%L;
    V n={};
    if(row) n=n+(p[r-W]-p[i-W]).cross(p[i]-p[i-W]);
    if(row<L-1){
       n=n+(p[i]-p[l]).cross(p[l+W]-p[l]);
       n=n+(p[r]-p[i]).cross(p[i+W]-p[i]);
    }
    if(row){
       n=n+(p[i]-p[i-W]).cross(p[l]-p[i-W]);
       n=n+(p[r]-p[r-W]).cross(p[i]-p[r-W]);
    }
    if(row<L-1)n=n+(p[i+W]-p[i]).cross(p[l+W]-p[i]);
    s->out.normal[i]=n*(1.f/sqrtf(fmaxf(1.e-26f,n.dot(n))));
 });
#ifdef __CUDACC__
 CHECK(cudaGetLastError())
 if(wet){CHECK(cudaMemcpyAsync(result,&s->out,sizeof(Output),cudaMemcpyDeviceToHost,work_stream))}
 else{
   CHECK(cudaMemcpyAsync(result->p,s->out.p,M*sizeof(V),cudaMemcpyDeviceToHost,work_stream))
   CHECK(cudaMemcpyAsync(result->c,s->out.c,M*sizeof(V),cudaMemcpyDeviceToHost,work_stream))
   CHECK(cudaMemcpyAsync(result->t,s->out.t,M*sizeof(float),cudaMemcpyDeviceToHost,work_stream))
   CHECK(cudaMemcpyAsync(result->normal,s->out.normal,M*sizeof(V),cudaMemcpyDeviceToHost,work_stream))
 }
#else
 memcpy(result,&s->out,sizeof(Output));
#endif
 return 0;
}
