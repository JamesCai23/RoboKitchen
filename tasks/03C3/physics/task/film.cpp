// Assemble the active quads of one material on one support. No geometry,
// temperatures or exposure-dependent colours survive from another tick.
#include <algorithm>
#include <cmath>
#include <vector>
#include <cstdint>
using std::max;
using std::min;
static inline double unit(double x){return std::clamp(x,0.,1.);}
constexpr int fine=321;
// Atlas columns: x,y, texture, ridges, shading term, blisters.
extern "C" int wet(int nx,int ny,int i0,int j0,bool sauce,const double* atlas,const double* floor_z,
                   const double* fields,const double* origin,const double* rotation,
                   float* xyz,float* rgb,double* temps,int* quads,int* nfaces){
    int count=nx*ny;
    auto cell=[=](int k){return atlas+6*((k/ny+i0)*fine+k%ny+j0);};
    std::vector<unsigned char> valid(count);
    std::vector<int> ids(count,-1);
    for(int k=0;k<count;k++)
        valid[k]=fields[k]>(sauce?.00034:.00052) && floor_z[k]>=0;
    // Compact only vertices belonging to complete quads, in row order.
    int m=0;
    for(int i=0;i<nx-1;i++)for(int j=0;j<ny-1;j++){
        int k=i*ny+j;
        if(valid[k]&&valid[k+1]&&valid[k+ny]&&valid[k+ny+1]){
            for(int a:{k+ny,k+ny+1,k+1,k}){
                ids[a]=0;
                quads[m++]=a;
            }
        }
    }
    *nfaces=m/4;
    int n=0;
    constexpr double r[3]={.416,.017,.0025},o[3]={.39,.071,.008},oil[3]={.112,.039,.004};
    constexpr double w[3]={.748,.683,.54},s[3]={.58,.14,.023},raw[3]={.55,.50,.29};
    for(int k=0;k<count;k++){
        if(ids[k]<0)continue;
        ids[k]=n;
        const double* a=cell(k);
        const double x=a[0],y=a[1],floor=floor_z[k],texture=a[2],ridges=a[3],blisters=a[5];
        const double h=fields[k],small=fields[2*count+k];
        const double pulp=std::tanh((small-h)*105);
        temps[n]=fields[count+k]/h;
        double z;
        const double phase=unit(fields[4*count+k]/h);
        if(sauce){
            const double frac=unit(fields[3*count+k]/h);
            const double shade=.86+.27*pulp+.24*texture+.15*ridges+a[4];
            double u=max(0.,texture+.2*ridges);
            double highlights=phase*(u*u*u);
            for(int j=0;j<3;j++)
                rgb[3*n+j]=unit(r[j]*shade)*frac+unit(o[j]*shade)*(1-frac)+unit(oil[j]*highlights);
            z=floor+h+(.0015*pulp+.0011*texture+.00063*phase*ridges)*unit(h/.004);
        }else{
            const double base=fields[3*count+k];
            const double edge=unit(1-h/.008)*unit(base/.003);
            const double stain=std::clamp(edge*edge*(.74+.35*texture),0.,.82);
            const double shade=.92+.065*texture+.095*blisters-.16*edge;
            z=floor+base+h+(.00087*pulp+.00051*texture)*unit(h/.003);
            z+=phase*unit(h/.003)*(.00173*blisters+.00032*texture);
            for(int j=0;j<3;j++){
                const double curd=unit(w[j]*shade)*(1-stain)+stain*s[j];
                rgb[3*n+j]=unit(raw[j]*(.87+.07*texture))*(1-phase)+curd*phase;
            }
        }
        for(int j=0;j<3;j++){
            auto row=rotation+3*j;
            xyz[3*n+j]=x*row[0]+y*row[1]+z*row[2]+origin[j];
        }
        n++;
    }
    for(int k=0;k<m;k++)quads[k]=ids[quads[k]];
    return n;
}

// Rasterize the upper envelope of the exact float32 vertices used by USD.
// For a free-surface mesh, accept only vertices over this dish or pan.
static void raster(double* height,const double* center,const float* p,int pieces,
                       int stride,const long long* support,int j){
    for(int t=0;t<pieces;t++){
        if(support && support[t]!=j)continue;
        for(int k=t*stride;k<(t+1)*stride;k++){
            double dx=p[k*3]-center[0],dy=p[k*3+1]-center[1];
            if(!support && dx*dx+dy*dy>=.14*.14)continue;
            int x=std::clamp(int(std::nearbyint(dx*1000))+168,0,336);
            int y=std::clamp(int(std::nearbyint(dy*1000))+168,0,336);
            double& z=height[x*337+y];
            z=max(z,double(p[k*3+2]));
        }
    }
}
// Read-only descriptor list shared by the pan and both dish reductions.
// Vertices and per-piece support vectors are owned by the calling batch.
extern "C" void raster_batch(double* height,const double* center,
                             const std::uintptr_t* data,int count,int j){
    for(int i=0;i<count;++i,data+=4)
        raster(height,center,reinterpret_cast<const float*>(data[0]),int(data[1]),int(data[2]),
               reinterpret_cast<const long long*>(data[3]),j);
}
// Adjacent leaf vertices often query the same footprint. A separable
// maximum has the identical clipped support [i-2,i+1] x [j-2,j+1].
extern "C" void drape(const double* height,const double* center,double* q,
                       const double* fold,const double* offset,const double* z0,
                       int pieces,int stride){
    constexpr int width=337;
    static thread_local std::vector<double> tmp(width*width);
    for(int x=0;x<width;x++){
        const double *a=height+max(0,x-2)*width,*b=height+max(0,x-1)*width;
        const double *c=height+x*width,*d=height+min(x+1,width-1)*width;
        for(int y=0;y<width;y++)
            tmp[x*width+y]=max(max(a[y],b[y]),max(c[y],d[y]));
    }
    auto pair_max=[](int x,int y){
        const double* row=tmp.data()+x*width;
        double mid=max(row[max(0,y-1)],row[y]);
        double right=row[min(y+1,width-1)];
        return std::pair<double,double>{max(row[max(0,y-2)],max(mid,right)),
                                       max(mid,max(right,row[min(y+2,width-1)]))};
    };
    for(int k=0;k<pieces*stride;k++){
        double x=std::clamp(1000*(q[3*k]-center[0])+168,0.,336.);
        double y=std::clamp(1000*(q[3*k+1]-center[1])+168,0.,336.);
        int i=int(x),j=int(y);double a=x-i,b=y-j;
        auto lo=pair_max(i,j),hi=pair_max(min(i+1,width-1),j);
        double contact=lo.first*(1-a)*(1-b)+lo.second*(1-a)*b+
                       hi.first*a*(1-b)+hi.second*a*b;
        q[3*k+2]=max(contact+.00023+max(0.,fold[k]),z0[k/stride]+fold[k]-offset[k]);
    }
}
