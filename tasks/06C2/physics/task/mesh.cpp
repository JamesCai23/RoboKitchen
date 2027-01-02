// CPU display kernels only. Inputs belong to a single pre-step snapshot.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

extern "C" int surface(int n, int count, const float *p, const int32_t *faces,
                       float *box, float *out) {
    if (n <= 0) return 1;
    for (int k=0;k<3;k++) box[k]=box[k+3]=p[k];
    for (int i=1;i<n;i++) for (int k=0;k<3;k++) {
        box[k]=std::min(box[k],p[3*i+k]);
        box[k+3]=std::max(box[k+3],p[3*i+k]);
    }
    if (!out) return 0;
    // Same float face cross products and double reduction order as bincount.
    std::vector<double> v(3*n);
    for (int i=0;i<count;i++) {
        const auto *f=faces+3*i;
        for (int j=0;j<3;j++) if (f[j]<0 || f[j]>=n) return 2;
        const auto *a=p+3*f[0], *b=p+3*f[1], *c=p+3*f[2];
        float u[3],w[3];
        for (int k=0;k<3;k++) {u[k]=b[k]-a[k]; w[k]=c[k]-a[k];}
        for (int k=0;k<3;k++) {
            int j=(k+1)%3,l=(k+2)%3;
            float m=u[j]*w[l]-u[l]*w[j];
            for (int r=0;r<3;r++) v[3*f[r]+k]+=m;
        }
    }
    for (int i=0;i<3*n;i+=3) {
        double length=std::max(1.e-16,std::sqrt(v[i]*v[i]+v[i+1]*v[i+1]+v[i+2]*v[i+2]));
        for (int k=0;k<3;k++) out[i+k]=float(v[i+k]/length);
    }
    return 0;
}

// Relative to the last tessellation, never recursively modify the pigment.
extern "C" void toast(int n, double factor, const float *gain, const float *bias,
                      const float *light, const double *base, const float *color,
                      const float *tint, float *out) {
    for (int i=0;i<n;i++) {
        double value=std::clamp(factor*gain[i]+bias[i],0.,1.);
        double diff=(value-base[i])*light[i];
        for (int k=0;k<3;k++)
            out[3*i+k]=float(std::clamp(color[3*i+k]+diff*tint[k],.001,1.));
    }
}
