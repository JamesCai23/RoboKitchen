// 04P CPU measurement kernels. Inputs are the current native pose and exposure.
// No Kit calls, solver state, camera output or cross-tick observation cache.
#include <algorithm>
#include <cmath>
#include <cstdint>

namespace {
inline double dot3(const double* a, const double* b, int stride) {
    return a[0]*b[0]+a[1]*b[stride]+a[2]*b[2*stride];
}
}

// Reproduce the authored rounded, tapered interior with a single pass over
// each convex envelope. Close decisions go through the NumPy oracle.
extern "C" void inside(int n, const int* indices,const int* offsets,const double* pts,
        const double* poses,const double* rotations,int j,double w,double h,double z,int* results) {
    const auto* R=rotations+9*j;
    for (int part=0;part<n;++part) {
        const int body=indices[part];
        double diff[3],d[3];
        for (int a=0;a<3;++a) diff[a]=poses[7*body+a]-poses[7*j+a];
        for (int a=0;a<3;++a) d[a]=dot3(diff,R+a,3);
        double margin=std::min({w-std::abs(d[0]),h-std::abs(d[1]),d[2]+.0007,z+.001-d[2]});
        for (int i=offsets[part];margin>=-1e-11 && i<offsets[part+1];++i) {
            double world[3],p[3];
            for (int a=0;a<3;++a) world[a]=dot3(pts+3*i,rotations+9*body+3*a,1);
            for (int a=0;a<3;++a) p[a]=dot3(world,R+a,3)+d[a];
            const double x=std::abs(p[0]),y=std::abs(p[1]);
            const double f=std::clamp((p[2]-.002)/(z-.002),0.,1.);
            const double radius=.008+.003*f, off=.0035-.002*f+radius;
            const double u=x-w+off,v=y-h+off;
            const double a=std::max(0.,u),b=std::max(0.,v);
            const double gap=std::sqrt(a*a+b*b)+std::min(std::max(u,v),0.)-radius;
            margin=std::min({margin,p[2]-.0010,z+.0003-p[2],w-.00235-x,h-.00235-y,.00025-gap});
        }
        results[part]=std::abs(margin)<1e-11 ? -1 : int(margin>0.);
    }
}

// Stable screen-order grouping. Mirror NumPy linspace endpoint inclusion
// and the median of absolute errors in mm. No pixel is reprojected to RGB.
extern "C" int registration(int n,int nlabels,const std::uint32_t* mask,const float* z,
        const double* rays,const double* eye,const double* desc,const double* poses,
        const double* rot,int* counts,int* cursor,int* positions,double* errors,
        double* residuals) {
    std::fill(counts,counts+nlabels,0);
    std::fill(residuals,residuals+nlabels,-1.);
    for (int i=0;i<n;++i) {
        if (mask[i]>=static_cast<std::uint32_t>(nlabels)) return -1;
        ++counts[mask[i]];
    }
    int start=0;
    for (int k=0;k<nlabels;++k) {cursor[k]=start;start+=counts[k];}
    for (int i=0;i<n;++i) positions[cursor[mask[i]]++]=i;
    int shelf=0;
    for (int k=0;k<nlabels;++k) {
        const auto* spec=desc+k*8;
        const int b=int(spec[0]), code=int(spec[1]), count=counts[k];
        if (count<9 || code==0) continue;
        const int size=code==6 ? count : std::min(count,40);
        const double step=double(count-1)/(size-1);
        int used=0;
        for (int j=0;j<size;++j) {
            const int t=(j==size-1 ? count-1 : int(j*step));
            const int idx=positions[cursor[k]-count+t];
            const auto* ray=rays+3*idx;
            const double d=z[idx];
            if (!std::isfinite(d) || d<=0.) continue;
            if (code==6) {
                if (ray[2]>=-1e-7) continue;
                const double expected=(spec[2]-eye[2])/ray[2];
                const double x=eye[0]+expected*ray[0],y=eye[1]+expected*ray[1];
                if (expected>0. && x>spec[3] && x<spec[5] && y>spec[4] && y<spec[6])
                    errors[used++]=std::abs(d-expected);
                continue;
            }
            double pt[3];
            for (int a=0;a<3;++a) pt[a]=eye[a]+ray[a]*d;
            if (code==7) {errors[used++]=std::abs(pt[2]-spec[2]);continue;}
            if (b<0) continue;
            double p[3];
            for (int a=0;a<3;++a) pt[a]-=poses[7*b+a];
            for (int a=0;a<3;++a) p[a]=dot3(pt,rot+9*b+a,3);
            switch(code) {
            case 1:errors[used++]=std::abs(p[1]+.0566+.0018*(p[2]-.007)/.037);break;
            case 2:errors[used++]=std::abs(p[2]-spec[2]);break;
            case 3:
                if (std::abs(p[0])<spec[2] && std::abs(p[1])<spec[3])
                    errors[used++]=std::abs(p[2]-.002);
                break;
            case 4: {
                double square=0.;
                for (int a=0;a<3;++a) {
                    const double e=std::max({0.,p[a]-spec[5+a],spec[2+a]-p[a]});
                    square+=e*e;
                }
                errors[used++]=std::sqrt(square);
                break;
            }
            case 5:errors[used++]=std::abs(p[0]+spec[2]-spec[3]);break;
            }
        }
        if (code==6) shelf=used;
        if (used<6) continue;
        const int half=used/2;
        std::nth_element(errors,errors+half,errors+used);
        double median=errors[half];
        if (used%2==0) median=.5*(median+*std::max_element(errors,errors+half));
        residuals[k]=median*1000.;
    }
    return shelf;
}
