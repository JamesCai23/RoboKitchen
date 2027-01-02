// Invert the 4 mm neighbour query. Each live vertex tests just those
// orthographic rays that can come within range. This does not render a
// synthetic depth map. The actual RTX first hit decides every distance.
#include <algorithm>
#include <cmath>
#include <cstdint>
struct Surface {
    const float *vertices;
    const double *temp;
    int count, tag;
    double x,y,z,c,s;
};
extern "C" void register_hits(const Surface *meshes, int n,
                              const double *hits, const double *eye,
                              double width, double h, double c,
                              double *best, double *temps, uint16_t *mask,
                              const uint16_t *preferred, uint8_t *ties) {
    constexpr int W=288,H=162;
    const double scale=W/width, delta=.004001*scale;
    for(int i=0;i<n;i++) {
        const auto& m=meshes[i];
        for(int j=0;j<m.count;j++) {
            const float *v=m.vertices+3*j;
            const double x=(m.c*v[0]+m.s*v[2])+m.x;
            const double px=(x-eye[0])*scale+144.-.625;
            if(px < -delta || px > W-1+delta)continue;
            const double y=v[1]+m.y, z=(m.c*v[2]-m.s*v[0])+m.z;
            const double py=81.-.625-((y-eye[1])*c+(z-eye[2])*h)*scale;
            if(py < -delta || py > H-1+delta)continue;
            const int bx=std::max(0,int(std::ceil(px-delta)));
            const int ex=std::min(W-1,int(px+delta));
            const int by=std::max(0,int(std::ceil(py-delta)));
            const int ey=std::min(H-1,int(py+delta));
            for(int row=by;row<=ey;row++) {
                for(int k=row*W+bx;k<=row*W+ex;k++) {
                    const double dx=x-hits[3*k],dy=y-hits[3*k+1],dz=z-hits[3*k+2];
                    const double ds=dx*dx+dy*dy+dz*dz;
                    // A closer point always wins. Only a distance tie with
                    // identical material temperature can use the native mesh ID.
                    // No value at or beyond 4 mm can populate an invalid ray.
                    if(ds<best[k]) {
                        best[k]=ds;mask[k]=m.tag;temps[k]=m.temp[j];ties[k]=0;
                    } else if (mask[k] && mask[k]!=m.tag && ds==best[k] &&
                               temps[k]==m.temp[j]) {
                        ties[k]|=1;
                        if(preferred[k]==m.tag) {
                            mask[k]=m.tag;
                            ties[k]|=2;
                        }
                    }
                }
            }
        }
    }
}

// Same unnormalised cross products and accumulation order as shape.normals.
// Preserve precision and triangle order even for nearly degenerate faces.
extern "C" void accumulate_normals(const float *v, const int *f, int nf,
                                   float *cross, float *n) {
    for(int i=0;i<nf;i++) {
        const float *a=v+3*f[i*3],*b=v+3*f[i*3+1],*c=v+3*f[i*3+2];
        const float bx=b[0]-a[0],by=b[1]-a[1],bz=b[2]-a[2];
        const float cx=c[0]-a[0],cy=c[1]-a[1],cz=c[2]-a[2];
        cross[3*i]=by*cz-bz*cy;cross[3*i+1]=bz*cx-bx*cz;cross[3*i+2]=bx*cy-by*cx;
    }
    for(int j=0;j<3;j++)for(int i=0;i<nf;i++) {
        float *out=n+3*f[3*i+j];
        for(int k=0;k<3;k++)out[k]+=cross[3*i+k];
    }
}
