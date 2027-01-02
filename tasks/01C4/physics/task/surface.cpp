// Same wetted interface as Section.pieces, applied to the existing peel mesh.
// Face count, material coordinates and thermal solver are unchanged.
#include <cmath>
#include <algorithm>
#include <vector>
#include <cstring>
constexpr int N=113, H=25, R=51;
static double clip(double x,double lo,double hi){return std::max(lo,std::min(hi,x));}

extern "C" void wet(double s,const double *p0,const double *dp,const double *c0,const double *r0,
                    const double *layer,const double *angles,const double *texture,const double *powers,
                    double *p,float *c,float *r){
    const double* inner=layer;
    const double* outer=layer+N;
    const double* edge=layer+2*N;
    const double* under=layer+3*N;
    double in_mean=0,un_mean=0;
    for(int i=0;i<N;i++){in_mean+=inner[i];un_mean+=under[i];}
    in_mean/=N;un_mean/=N;
    double radial[N],height[N],base[N],cap[N];
    const double tint[3]={1+.018*s,1-.23*s,1-.36*s};
    auto apply=[&](int j,int i,double dr,double dz,double h){
        const int k=j*N+i;
        const double w=1-std::exp(-h/.000052);
        const double xy[3]={dr*angles[i],dr*angles[N+i],dz};
        for(int m=0;m<3;m++){
            int q=3*k+m;
            p[q]=p0[q]+dp[q]*s+xy[m];
            c[q]=clip(c0[q]*tint[m]*(1-w*.075),.002,1.);
        }
        r[k]=clip(r0[k]*(1-.61*w)-.017*s,.092,.68);
    };
    for(int i=0;i<N;i++){
        double top=outer[i]*texture[(R-1)*N+i];
        cap[i]=top+outer[i]*1.4+edge[i]*.38-.000085*std::min(1.,top/.000065);
        base[i]=-under[i];
        radial[i]=1.11*edge[i];
        height[i]=radial[i]+.3*outer[i];
    }
    for(int j=0;j<H;j++){
        const double u=j/24.;
        const double fac=.83+.28*std::cos(6.283185307179586*u);
        const double a=.3*std::pow(u,5),b=std::pow(u,7),d=std::pow(1.-u,7);
        for(int i=0;i<N;i++){
            const double rim=edge[i]*fac+a*outer[i];
            apply(j,i,rim+s*angles[2*N+i],b*cap[i]+d*base[i],rim);
        }
    }
    for(int j=0;j<R;j++){
        const double *q=powers+6*j;
        for(int i=0;i<N;i++){
            double top=(in_mean+(inner[i]-in_mean)*q[0]+q[1]*(outer[i]-inner[i]))*texture[j*N+i];
            double low=un_mean+(under[i]-un_mean)*q[0];
            double z=top+(1.4*outer[i]+.38*edge[i])*q[2]-.000085*std::min(1.,top/.000065)*q[3];
            double dr=s*angles[2*N+i]*q[5];
            apply(H+j,i,radial[i]*q[4]+dr,-low,low);
            apply(H+R+j,i,height[i]*q[4]+dr,z,top);
        }
    }
}

extern "C" void normal(int n,int nf,const double *p,const int *f,float *result){
    static thread_local std::vector<double> v;
    v.assign(n*3,0.);
    for(int i=0;i<nf;i++){
        const double *a=p+3*f[i*3],*b=p+3*f[i*3+1],*c=p+3*f[i*3+2];
        double x=b[0]-a[0],y=b[1]-a[1],z=b[2]-a[2];
        double u=c[0]-a[0],v1=c[1]-a[1],w=c[2]-a[2];
        double nx=y*w-z*v1,ny=z*u-x*w,nz=x*v1-y*u;
        for(int j=0;j<3;j++){
            int index=3*f[i*3+j];
            v[index]+=nx;v[index+1]+=ny;v[index+2]+=nz;
        }
    }
    for(int k=0;k<n*3;k+=3){
        double x=v[k],y=v[k+1],z=v[k+2],l=std::sqrt(x*x+y*y+z*z);
        if(l<1e-14){x=y=0;z=l=1;}
        result[k]=x/l;result[k+1]=y/l;result[k+2]=z/l;
    }
}

#include <cstdint>
#include <unordered_map>
// Evaluate the original sensor rays in the measured local body frame.
// Index 0 is unknown. All material values enter as degrees Celsius.
extern "C" void thermometry(int n,const uint32_t *tags,const uint32_t *parts,const double *temp,
      const double *frame,const double *pose,const double *cells,double focal,
      const uint32_t *mask,const float *depth,uint16_t *output,uint16_t *classes,uint32_t *counts){
    std::unordered_map<uint32_t,int> mapping;
    for(int k=0;k<n;k++) mapping.emplace(tags[k],k);
    int k=-1;uint32_t last=0;
    for(int index=0;index<288*162;index++){
        double z=depth[index];
        if(!(z>0.) || !std::isfinite(z))continue;
        if(mask[index]!=last||index==0||last==0){
            auto it=mapping.find(last=mask[index]);
            k=(it==mapping.end()?-1:it->second);
        }
        if(k<0)continue;
        int part=parts[k];
        double T=temp[k];
        if(part>=1&&part<=12){
            double u=(4*(index%288)-573.5)/focal,v=(4*(index/288)-321.5)/focal;
            auto *base=pose+(part-1)*13;
            double d[3],point[3];
            for(int j=0;j<3;j++){
                const double *a=frame+4*j;
                d[j]=a[3]+(a[0]*u+a[1]*v+a[2])*z-base[j];
            }
            for(int j=0;j<3;j++)point[j]=d[0]*base[j+3]+d[1]*base[j+6]+d[2]*base[j+9];
            if(std::abs(point[2])>.0056 || std::hypot(point[0],point[1])>=base[12])continue;
            double q=clip((point[2]+.005)*900.-.5,0.,8.);
            int layer=std::min(7,int(q));const double *b=cells+(part-1)*9;
            T=b[layer]+(q-layer)*(b[layer+1]-b[layer]);
        }
        auto c=static_cast<uint16_t>(std::nearbyint((T+273.15)*100));
        output[index]=c;classes[index]=part;
        auto *count=counts+3*k;
        if(!count[0]||c<count[1])count[1]=c;
        if(c>count[2])count[2]=c;
        ++count[0];
    }
}

// Map a native actor ID on first contact, then integrate in sensor order.
// The sensor is read on every 1/320 s step including the knife reaction.
extern "C" int contacts(int sensors,int mapped,const uint64_t *known,const int *keys,
    const float *force,const float *p,const float *normal,const float *gap,
    const uint32_t *count,const uint32_t *start,const uint64_t *other,
    const double *origin,double *data,double *edge) {
    int map[4096],n=0;
    for(int a=0;a<sensors;a++){
        if(!count[a])continue;
        if(start[a]>=4096 || count[a]>4096-start[a] || (n+=count[a])>=4096)return -2;
        for(unsigned j=start[a];j<start[a]+count[a];j++){
            int b=0;
            while(b<mapped && known[b]!=other[j])++b;
            if(b==mapped)return int(j); // no accumulator touched yet
            map[j]=keys[b*sensors+a];
        }
    }
    *edge=0;
    for(int a=0;a<sensors;a++){
        for(unsigned k=0;k<count[a];k++){
            const unsigned j=start[a]+k;
            int key=map[j];
            double f=std::abs(double(force[j]));
            if(key==0 || f<1e-9)continue;
            double *q=data+6*key;
            q[0]+=f;
            for(int m=0;m<3;m++)q[1+m]+=f*(p[3*j+m]-origin[m]);
            q[4]=std::min(q[4],double(gap[j]));
            double z=f*std::abs(normal[3*j+2]);
            q[5]+=z;
            if(key==1)*edge+=z;
        }
    }
    return -1;
}

extern "C" void bounds(int n,const double *xyz,float *box) {
    for(int j=0;j<3;j++){
        double lo=xyz[j],hi=lo;
        for(int i=1;i<n;i++){
            lo=std::min(lo,xyz[3*i+j]);
            hi=std::max(hi,xyz[3*i+j]);
        }
        box[j]=lo;box[j+3]=hi;
    }
}

// One call per dirty section. Keep the double precision surface through
// the normal calculation. Convert only when packing native USD attributes.
extern "C" void wet_packet(double s,const double *p0,const double *dp,const double *c0,
    const double *r0,const double *layer,const double *angles,const double *texture,
    const double *powers,double *p,float *c,float *r,int nf,const int *faces,
    float *xyz,float *normals,float *box) {
    constexpr int n=(H+2*R)*N;
    wet(s,p0,dp,c0,r0,layer,angles,texture,powers,p,c,r);
    normal(n,nf,p,faces,normals);
    bounds(n,p,box);
    std::copy(p,p+3*n,xyz);
}
