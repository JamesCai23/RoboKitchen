// Full-resolution update of a single active crumb surface. The inputs use
// SI units except for retained liquid (grams). Round only on USD export.
#include <algorithm>
#include <cmath>
using std::min;
using std::max;
using std::clamp;

static double sample(const double *field, double x, double y) {
    // Same bilinear nearest-boundary extension as map_coordinates(order=1).
    x=clamp(x,0.,30.); y=clamp(y,0.,30.);
    int i=int(x), j=int(y), u=min(i+1,30), v=min(j+1,30);
    double dx=x-i, dy=y-j;
    return field[j*31+i]*(1-dy)*(1-dx)+field[j*31+u]*(1-dy)*dx
          +field[v*31+i]*dy*(1-dx)+field[v*31+u]*dy*dx;
}

// Bilinear paste sampling and the ordered capillary margins depend on
// the two attached seams. For a vertical face, moisture displaces X/Y
// only, so the margin of the second seam depends on the first, but
// neither margin depends on uptake, gelation or browning.
extern "C" int crumb(int n, int half, int axis, int sign, int rebuild,
                      const double *base, const double *albedo,
                      const double *grain, const double *world_x,
                      const double *state, const double *heights,
                      const double *adhesion, const double *shear,
                      double *seams, float *points, float *color, float *rough) {
    const double W=state[0], L=state[1], H=state[2];
    const double *uptake=state+3, *brown=state+9;
    const int face=axis*2+(sign>0);
    const double wet=min(1.,uptake[face]/(axis<2?.46:3.6));
    const double set=state[15], film=state[16];
    const bool cut=(axis==0 && (sign>0)==(half%2==0));
    constexpr double crust[]={1.,.535,.064}, toast[]={.177,.037,.004};
    constexpr double pigments[][3]={{.19,.003,.014},{.55,.204,.042}};
    int dirty=0;
    for(int i=0;i<n;++i) {
        const double *p=base+i*3, *c=albedo+i*3;
        const double g=grain[i], clipped=clamp(g,-2.,2.);
        double coating=wet, toasted=brown[face];
        // Inward cut faces remain white beyond the soaked margin.
        if(cut) for(int f=2;f<6;++f) {
            const double size=f<4?L:H;
            const double band=clamp(1.-(size*.5-(f%2?1:-1)*p[f/2])/(.0015+.00018*clipped),0.,1.);
            coating=max(coating,band*min(1.,uptake[f]/.42));
            toasted=max(toasted,band*brown[f]);
        }
        const double pore=clamp(1.-c[0]/.88,0.,1.);
        const double mobile=coating*(1.-.72*set)+.38*min(1.,film/.31);
        const double damp=clamp(mobile*(.79+.59*pore+.115*g),0.,1.);
        const float r=float(clamp(.67+.074*g-.46*damp,.17,.87));
        if (rough[i]!=r) { dirty|=4; rough[i]=r; }
        double q[]={p[0],p[1],p[2]}, rgb[3];
        q[axis]+=sign*(.00018*g*wet*set+.00047*damp*pore);
        const double depth=clamp(toasted*(1.18+.42*g+.52*pore),0.,1.);
        for(int j=0;j<3;++j) {
            double a=(c[j]+(c[j]*crust[j]-c[j])*coating)*(1.-.115*damp);
            rgb[j]=a*(1.-depth)+toast[j]*(1.+.24*clipped)*depth;
        }
        const double t=clamp(q[2]/H+.5,0.,1.);
        // Evaluate both seams in order. The first changes the second margin.
        for(int side : {-1,1}) {
            int layer=side<0 ? half-2 : half;
            if(layer<0 || layer>=6 || adhesion[layer/2]==0.)continue;
            const int seam=layer/2;
            double *slot=seams+4*i+(side+1);
            if(rebuild) {
                const double x=(p[0]/(.5*W)+.5)*30., y=(p[1]/L+.5)*30.;
                slot[0]=sample(heights+layer*961,x,y)*adhesion[seam];
            }
            double local=slot[0];
            if(local==0.)continue;
            if(axis<2 && rebuild) {
                const double y=(p[1]/L+.5)*30.;
                double a=clamp(y,0.,30.)*23./30.;
                int k=min(22,int(a));
                const double *drag=shear+seam*24;
                const double travel=drag[k]+(a-k)*(drag[k+1]-drag[k]);
                const double near=clamp(1.-std::abs(world_x[i])/.002,0.,1.);
                const double wick=local*(.59+.18*clamp(g,-1.,1.)+near*min(.85,travel*95.));
                const double margin=max(0.,H*.5-side*q[2]);
                slot[1]=clamp(wick/.00033,0.,1.)*std::exp(-margin/max(.00001,wick*.71));
            }
            if(axis<2) for(int j=0;j<3;++j)rgb[j]+=slot[1]*(pigments[seam==1][j]-rgb[j]);
            q[2]-=side*.50*local*(side==1?t:1.-t);
        }
        for(int j=0;j<3;++j) {
            const int k=3*i+j;
            const float position=float(q[j]), pigment=float(rgb[j]);
            if(points[k]!=position) { dirty|=1; points[k]=position; }
            if(color[k]!=pigment) { dirty|=2; color[k]=pigment; }
        }
    }
    return dirty;
}
