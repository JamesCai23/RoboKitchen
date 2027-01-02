// Current centres and ellipsoid radii, same sphere grid and unit normals as
// the NumPy renderer. Float narrowing occurs exactly at the USD boundary.
#include <cmath>
extern "C" void emit_droplets(int n, int m, const double *v, const double *pos,
                             const double *rad, float *p, float *normal) {
    for(int i=0;i<n;++i) {
        const double *a=pos+3*i, *r=rad+3*i;
        for(int j=0;j<m;++j) {
            const double *s=v+3*j;
            double x=s[0]/r[0],y=s[1]/r[1],z=s[2]/r[2];
            const double d=std::sqrt(x*x+y*y+z*z);
            for(int k=0;k<3;++k)p[k]=static_cast<float>(a[k]+s[k]*r[k]);
            normal[0]=x/d; normal[1]=y/d; normal[2]=z/d;
            p+=3;normal+=3;
        }
    }
}
