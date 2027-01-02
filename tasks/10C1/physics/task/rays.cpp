#include <vector>
#include <cmath>
#include <algorithm>
// Perspective-correct depth and temperature at native pixel centres (4x decimation).
extern "C" void raster(int n,const float *p,const int *f,const int *id,const float *temp,
                        float *D,float *C,int *I){
  for(int i=0;i<n;i++){
    const int a=f[3*i],b=f[3*i+1],c=f[3*i+2];
    const float *A=p+3*a,*B=p+3*b,*E=p+3*c;
    if(std::min({A[2],B[2],E[2]})<=.009f) continue;
    float x=A[0],y=A[1],dx=B[0]-x,dy=B[1]-y,ex=E[0]-x,ey=E[1]-y;
    float det=dx*ey-dy*ex;
    if(fabs(det)<1e-9)continue;
    int x0=std::max(0,(int)ceilf(std::min({x,B[0],E[0]})));
    int x1=std::min(287,(int)floorf(std::max({x,B[0],E[0]})));
    if(x0>x1)continue;
    int y0=std::max(0,(int)ceilf(std::min({y,B[1],E[1]})));
    int y1=std::min(161,(int)floorf(std::max({y,B[1],E[1]})));
    for(int v=y0;v<=y1;v++)for(int u=x0;u<=x1;u++){
      float j=((u-x)*ey-(v-y)*ex)/det,k=(dx*(v-y)-dy*(u-x))/det,l=1-j-k;
      if(j<0 || k<0 || l<0)continue;
      j/=B[2];k/=E[2];l/=A[2];float z=1/(j+k+l);int t=v*288+u;
      if(z<D[t]){D[t]=z;C[t]=z*(l*temp[a]+j*temp[b]+k*temp[c]);I[t]=id[i];}
    }
  }
}

// Culling is restricted to the CPU thermometer, never the native scene.
extern "C" void project(int n, int nf, const float *p,const int *f,const int *id,
                        const float *temp,const double *matrix,const float *extent,
                        float *D,float *C,int *I,double fx,double fy) {
    auto view=[&](double x,double y,double z, double &u,double &v,double &w){
        x-=matrix[12];y-=matrix[13];z-=matrix[14];
        u=fx*(matrix[0]*x+matrix[1]*y+matrix[2]*z);
        v=-fy*(matrix[4]*x+matrix[5]*y+matrix[6]*z);
        w=-(matrix[8]*x+matrix[9]*y+matrix[10]*z);
    };
    unsigned outside=31;
    for(int i=0;i<8;++i){
        double x,y,z;
        view(extent[(i&1)*3],extent[1+((i>>1)&1)*3],extent[2+((i>>2)&1)*3],x,y,z);
        outside&= (x>576*z) | ((x<-576*z)<<1) | ((y>324*z)<<2) | ((y<-324*z)<<3) | ((z<=.009)<<4);
    }
    if(outside)return;
    thread_local std::vector<float> q;
    q.resize(3*n);
    for(int i=0;i<3*n;i+=3) {
        double x,y,z;
        view(p[i],p[i+1],p[i+2],x,y,z);
        q[i]=(573.5+x/std::max(.001,z))*.25;
        q[i+1]=(321.5+y/std::max(.001,z))*.25;
        q[i+2]=z;
    }
    raster(nf,q.data(),f,id,temp,D,C,I);
}

extern "C" void bounds(int n,const float *p,float *box){
    for (int j=0;j<3;++j)box[j]=box[j+3]=p[j];
    for (int i=3;i<3*n;i+=3)for(int j=0;j<3;++j){
        box[j]=std::min(box[j],p[i+j]);box[j+3]=std::max(box[j+3],p[i+j]);
    }
}

// Rigid per-cell transport of all triangle vertices with the current
// orientation, contraction and translation from the bed solver.
extern "C" void carry(int n,const int *piece,const double *local,const double *rot,
                      const double *scale,const double *mid,double *x){
    for(int i=0;i<n;i++){
        int j=piece[i];
        auto a=local+3*i;
        for(int k=0;k<3;k++){
            auto m=rot+j*9+k*3;
            x[3*i+k]=(a[0]*m[0]+a[1]*m[1]+a[2]*m[2])*scale[j]+mid[j*3+k];
        }
    }
}

// All cells of this parent are on the bed. The partly released case
// still uses carry() plus the feeder transform for cells on the tile.
extern "C" void landed_cells(int n,const int *piece,const double *local,
                    const double *rot,const double *scale,const double *mid,
                    const double *raw,double tint,double coat,float *x,float *rgb){
    const double pigment[]={.248*coat,.016*coat,.001*coat};
    for(int i=0;i<n;i++){
        int j=piece[i];
        auto a=local+3*i;
        for(int k=0;k<3;k++){
            auto m=rot+j*9+k*3;
            x[3*i+k]=(a[0]*m[0]+a[1]*m[1]+a[2]*m[2])*scale[j]+mid[j*3+k];
            rgb[3*i+k]=std::clamp(raw[3*i+k]*tint+pigment[k],0.,1.);
        }
    }
}

// World points go directly into the float32 arrays shared by USD and rays.
// The four independent matrices include the live tissue contraction.
extern "C" void quarters(int n,const int *piece,const double *local,
                    const double *rot,const double *mid,float *x){
    for(int i=0;i<n;i++){
        int j=piece[i];
        auto a=local+3*i;
        for(int k=0;k<3;k++){
            auto m=rot+j*9+k*3;
            x[3*i+k]=a[0]*m[0]+a[1]*m[1]+a[2]*m[2]+mid[j*3+k];
        }
    }
}
#include <cstring>
extern "C" int changed(const void *a,const void *b,size_t bytes){
    return std::memcmp(a,b,bytes)!=0;
}

// Measure each referenced vertex once. Preserve the multiplicity of every
// incident triangle in the penetration count and include high points in top.
extern "C" void clearance_mesh(int n, int nf, const float *points, const int *faces,
             const int *part, const int *released, int limit, const double *pot, double *result){
    thread_local std::vector<int> counts;
    counts.assign(n,0);
    for(int j=0;j<nf;++j){
        unsigned id=part[j];
        if(id>=unsigned(limit) || !released[id])continue;
        ++counts[faces[3*j]]; ++counts[faces[3*j+1]]; ++counts[faces[3*j+2]];
    }
    constexpr double da=3.14159265358979323846/110.;
    for(int i=0;i<n;++i)if(counts[i]){
        double z=points[3*i+2]-pot[2];
        result[2]=std::max(z,result[2]);
        if(z>=.12)continue;
        double x=points[3*i]-pot[0],y=points[3*i+1]-pot[1];
        double angle=std::fmod(std::atan2(y,x),2*da);
        if(angle<0)angle+=2*da;
        double r=std::hypot(x,y)*std::cos(angle-da)/std::cos(da);
        double floor=std::max({0.,(r-.102)*.5,.002+2*(r-.106)});
        result[0]=std::min(result[0],z-floor);
        result[1]=std::min(result[1],.108-r);
        if(z<floor-.000002 || r>.108002)result[3]+=counts[i];
    }
}
