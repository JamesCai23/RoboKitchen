/* CPU-only FP64 shallow-water update. No time or integration shortcuts.
 * Keep the row-major wet-cell reduction order used by numpy.mean(float64).
 * The two grids have 901 and 1517 wet cells, below a NumPy buffer block. */
#include <stdint.h>
#include <string.h>

static double pair_sum(const double *p, int n) {
    if (n > 128) {
        int a = (n/2) & ~7;
        return pair_sum(p,a) + pair_sum(p+a,n-a);
    }
    double s = -0.;
    int j=0;
    if (n>=8) {
        double t[8];
        memcpy(t,p,sizeof t);
        for(j=8; j+8<=n; j+=8)
            for(int i=0;i<8;++i) t[i]+=p[j+i];
        s=((t[0]+t[1])+(t[2]+t[3]))+((t[4]+t[5])+(t[6]+t[7]));
    }
    for(;j<n;++j) s+=p[j];
    return s;
}

void waves(int n, double *restrict h, double *restrict v, const uint8_t *restrict inside,
           const double *restrict sink, double factor) {
    double slab[47*47],wet[45*45];
    const int stride=n+2;
    for(int step=0;step<10;++step) {
        for(int y=0;y<n;y++) {
            double *row=slab+(y+1)*stride+1;
            if(sink) for(int x=0;x<n;x++) row[x]=h[y*n+x]+sink[y*n+x];
            else memcpy(row,h+y*n,n*sizeof(double));
            row[-1]=row[0];
            row[n]=row[n-1];
        }
        memcpy(slab,slab+stride,stride*sizeof(double));
        memcpy(slab+(n+1)*stride,slab+n*stride,stride*sizeof(double));
        int count=0;
        for(int y=0;y<n;y++) {
            const double *row=slab+(y+1)*stride+1;
            for(int x=0;x<n;x++) {
                int i=y*n+x;
                double lap=row[x+stride]+row[x-stride]+row[x+1]+row[x-1]-4.*row[x];
                v[i]=inside[i] ? v[i]*.947+factor*lap : 0.;
                h[i]+=.005*v[i];
                if(inside[i]) wet[count++]=h[i];
            }
        }
        double mean=pair_sum(wet,count)/count;
        for(int i=0;i<n*n;i++) h[i]-=mean;
    }
}

/* Precomputed horizontal interpolation geometry only. Read the entire
 * current height, enthalpy or mass field for each request. */
void sample_grid(int count, int stride, const int32_t *restrict cell,
                 const double *restrict a, const double *restrict b,
                 const double *restrict field, double *restrict out) {
    for (int k=0;k<count;k++) {
        int j=cell[k];
        out[k]=(field[j]*(1.-a[k])+field[j+1]*a[k])*(1.-b[k])
              +(field[j+stride]*(1.-a[k])+field[j+stride+1]*a[k])*b[k];
    }
}

/* Avoid a second full-size float buffer and a comparison mask on stable
 * meshes. All heat lookups still use the FP64 geometry. */
int same_points(int count,const double *restrict data,const float *restrict old) {
    for (int k=0;k<count;k++) if ((float)data[k]!=old[k]) return 0;
    return 1;
}

/* Rotate local samples and translate into independent interleaved world
 * triples. Trigonometry and all anatomy inputs remain in the original model. */
void place(int count,int span,const double *p,const double *c,const double *s,
           const double *x,const double *y,const double *z,double *restrict out) {
    for(int i=0;i<count;i++)
        for(int j=i*span;j<(i+1)*span;j++){
            out[3*j]   =(x[j]*c[i]-y[j]*s[i])+p[3*i];
            out[3*j+1] =(x[j]*s[i]+y[j]*c[i])+p[3*i+1];
            out[3*j+2] =z[j]+p[3*i+2];
        }
}

/* Each dollop contributes to its own actual, possibly cropped footprint.
 * Deposit in packet order, matching the previous sparse row dot products. */
void film_heat(int count,const int32_t *end,const int32_t *cell,const double *coeff,
               const double *temp,double *restrict grid) {
    int k=0;
    for(int i=0;i<count;i++)
        for(;k<end[i];k++) grid[cell[k]]+=coeff[k]*temp[i];
}

/* Group the measured front hits, with the same pixel order as a stable
 * sort. Use only on compact ID spaces, never allocate by a sentinel. */
#include <math.h>
void group_hits(int n,int bins,const uint32_t *id,const float *z,
                int32_t *edge,int32_t *order) {
    for(int i=0;i<n;i++) if(z[i]>0 && isfinite(z[i])) ++edge[id[i]];
    int count=0;
    for(int k=0;k<=bins;k++) {
        count+=edge[k];
        edge[k]=count;
    }
    for(int i=n-1;i>=0;i--) if(z[i]>0 && isfinite(z[i]))
        order[--edge[id[i]]]=i;
}

/* Each grain has its own measured centre and its own stored hull. */
void shift_hulls(int n,const double *restrict offset,const double *restrict xyz,
                 double *restrict result) {
    for(int i=0;i<n;i++) {
        for(int k=i*180;k<(i+1)*180;k+=3) {
            result[k]=offset[k]+xyz[3*i];
            result[k+1]=offset[k+1]+xyz[3*i+1];
            result[k+2]=offset[k+2]+xyz[3*i+2];
        }
    }
}
