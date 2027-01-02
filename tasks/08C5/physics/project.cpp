// Exact order-1 interpolation with nearest extension on the half-thigh chart.
#include <algorithm>
#include <cmath>
extern "C" void sample_grid(int n,int rows,int cols,const double *uv,
                             const double *field,double *out) {
    for(int k=0;k<n;++k) {
        const double u=std::clamp(uv[k],0.,double(rows-1));
        const double v=std::clamp(uv[n+k],0.,double(cols-1));
        const int i=int(u),j=int(v);
        const double a=u-i,b=v-j;
        const int I=std::min(i+1,rows-1),J=std::min(j+1,cols-1);
        out[k]=field[i*cols+j]*(1-a)*(1-b)+field[i*cols+J]*(1-a)*b
             +field[I*cols+j]*a*(1-b)+field[I*cols+J]*a*b;
    }
}

// Vertex colours on the existing material chart. All inputs are local tissue
// fields or fixed anatomical variation. No state is retained between exposures.
namespace {
using std::clamp;
struct Grain {double ridges, noise, pores, speck, fat, fascia, lobe, bubbles, folia;};
struct RGB { double c[3]; };
struct Section { double fibre, juice, bundle, partition; };
static_assert(sizeof(Grain)==9*sizeof(double) && sizeof(Section)==4*sizeof(double));
constexpr RGB red{{.53,.145,.126}}, cream{{.93,.77,.60}}, set{{.84,.72,.57}};
constexpr RGB skin{{.88,.69,.52}}, baked{{.91,.55,.18}}, burn{{.18,.4,.159}};
constexpr RGB white{{.93,.88,.77}}, amber{{.52,.215,.015}}, leaf{{.021,.16,.008}};
constexpr RGB cooked{{.97,.86,.74}}, seamFat{{.98,.83,.57}};
}
extern "C" void pigment(int n, int hasHerb, const Grain *g, const double *cookedFrac,
        const double *brown, const double *flour, const double *pepper,
        const double *parsley, const double *glaze, RGB *raw, RGB *flesh,
        RGB *tint, double *sk, float *rough, float *coat) {
    for(int i=0;i<n;++i) {
        const auto &a=g[i];
        const double creamFrac=std::max(a.fat*.86,a.fascia*.72);
        const double br=brown[i], wet=glaze[i];
        const double roast=clamp(br*(.79+.135*a.lobe+.11*a.noise+.055*a.speck+
                                     .17*a.bubbles-.17*a.fat),0.,1.14);
        const double ch=roast>.71 ? std::pow(clamp((roast-.71)*2.35,0.,.98),1.23) : 0.;
        const double dust=clamp(flour[i]/.002,0.,.78)*(1-br)*(.58+.11*a.noise);
        const double herb=hasHerb ? clamp((a.folia+.33*a.noise-1.38+
                .52*std::tanh(parsley[i]/.00005))*3.8,0.,1.)*std::sqrt(wet) : 0.;
        for(int k=0;k<3;++k) {
            double r=red.c[k]*(.9+.055*a.ridges+.085*a.noise);
            r=r*(1-creamFrac)+cream.c[k]*creamFrac;
            raw[i].c[k]=r;
            flesh[i].c[k]=r*(1-cookedFrac[i])+set.c[k]*(.95+.07*a.ridges)*cookedFrac[i];
            const double bare=skin.c[k]*(.93+.05*a.noise-.18*a.pores);
            const double toast=(baked.c[k]-burn.c[k]*roast)*(1-.95*ch)*(.91+.064*a.speck);
            double c=bare+(toast-bare)*std::min(1.,br*2.2);
            c+=dust*(white.c[k]-c);
            c*=1-.83*(std::min(1.,pepper[i]/.000005)*a.pores);
            c+=(amber.c[k]*(.92+.12*a.noise+.06*a.speck)-c)*(.37*wet);
            tint[i].c[k]=c*(1-herb)+leaf.c[k]*herb;
        }
        sk[3*i+2]-=.00035*herb;
        rough[i]=clamp(.29+.075*br-.298*wet+.027*a.speck+.094*herb,.054,.54);
        coat[i]=.91*wet*(1.-.53*herb);
    }
}
extern "C" void cut_face(int count, int rows, int side, int seam, const Section *s,
        const int *rim, const double *levels, const double *terms, const double *peaks,
        const double *water, const RGB *raw, const RGB *flesh, const RGB *tint,
        const RGB *sk, const RGB *mx, float *xyz, float *col, float *rough) {
    for(int l=0;l<rows;++l) {
        const double t=levels[l];
        for(int j=0;j<count;++j) {
            int i=l*count+j, p=rim[j];
            const auto &a=s[i];
            const double *term=terms+5*i;
            const double wet=clamp(.18+.8*water[j]+.065*a.juice,0.,1.);
            const double setf=clamp((peaks[i]-39)/33,0.,1.);
            const double value=term[2],fascia=term[3],cap=term[4];
            for(int k=0;k<3;++k) {
                double x=sk[p].c[k]*(1-t)+mx[p].c[k]*t;
                if(k==0 && j<seam) x-=side*term[0];
                if(k==1) x+=term[1];
                xyz[3*i+k]=x;
                double c=(raw[p].c[k]+(cooked.c[k]-raw[p].c[k])*setf)*value;
                c+=(seamFat.c[k]-c)*fascia;
                c+=(tint[p].c[k]-c)*cap;
                if(l==0) c=tint[p].c[k];
                if(l==rows-1) c=flesh[p].c[k];
                col[3*i+k]=clamp(c,.002,1.);
            }
            rough[i]=clamp(.34-.17*wet-.06*a.partition+.023*a.juice,.075,.45);
        }
    }
}

// Geometric displacement only. Keep the double intermediates used for
// smoothing and the independent pan/plate constraint on the camera side.
extern "C" void relief(int n, const double *rest, const double *recession,
        const double *damage, const double *sag, const double *base,
        const double *curl, const double *pores, const double *brown,
        const double *bumps, const double *lobe, const double *fat,
        const double *puncture, const double *thickness, double *top, double *bot) {
    for(int i=0;i<n;i++) {
        const double br=brown[i];
        const double fold=(.00055+.00067*br)*lobe[i]+.00024*fat[i];
        double b=base[i]+curl[i]-sag[i]+.00026*pores[i]-br*bumps[i]-fold+puncture[i]*pores[i];
        b+=thickness[i]*br;
        top[i]=std::max(rest[i]-recession[i]-damage[i]-sag[i],b+.0027);
        bot[i]=b;
    }
}

// Same 9 x 13 finite volumes and three conservative coating substeps.
// Keep the two oriented face passes and *separate* +/- accumulation in
// the same order as the solver (important for cancellation at rest).
extern "C" void skin_transport(double rho, double interval, const double *area,
        const double *retain, const double *pin, const double *z,
        const double *rows, const double *cols, double *mass, double *herb,
        double *T, const double *capacity) {
    constexpr int nx=9, ny=13, n=nx*ny;
    double mobile[n],depth[n],fraction[n],flux[n],leaf[n];
    for(int step=0;step<3;++step) {
        double dm[n]={},dh[n]={},energy[n]={};
        for(int i=0;i<n;++i) {
            mobile[i]=std::max(0.,mass[i]-rho*area[i]*retain[i]);
            depth[i]=mobile[i]/(rho*area[i]);
            fraction[i]=herb[i]/std::max(1.e-14,mass[i]);
        }
        for(int stride:{ny,1}) {
            const int count=stride==ny ? (nx-1)*ny : nx*(ny-1);
            const double *length=stride==ny ? rows : cols;
            for(int k=0;k<count;++k) {
                int a=stride==ny ? k : k+k/(ny-1), b=a+stride;
                double head=depth[a]-depth[b]+z[a]-z[b];
                int donor=head>0 ? a : b;
                double stress=rho*9.81*depth[donor]*std::abs(head)/length[k];
                double drive=head*std::max(0.,1.-pin[donor]/std::max(stress,1.e-12));
                double f=std::clamp(rho*std::min(area[a],area[b])*interval*2.1*drive,
                                    -.19*mobile[b],.19*mobile[a]);
                flux[k]=f;
                leaf[k]=f*fraction[f>0 ? a : b];
                dm[a]-=f;
                dh[a]-=leaf[k];
                energy[b]+=2950.*std::max(0.,f)*(T[5*a]-T[5*b]);
            }
            for(int k=0;k<count;++k) {
                int a=stride==ny ? k : k+k/(ny-1), b=a+stride;
                dm[b]+=flux[k];
                dh[b]+=leaf[k];
                energy[a]+=2950.*std::max(0.,-flux[k])*(T[5*b]-T[5*a]);
            }
        }
        for(int i=0;i<n;++i) {
            mass[i]+=dm[i];
            herb[i]+=dh[i];
            T[5*i]+=energy[i]/(capacity[5*i]+2950.*mass[i]);
        }
    }
}

// 9 x 13 columns, skin first. Flux accumulation uses the same three
// oriented +/- passes as the array solver. Keep reductions in NumPy.
extern "C" void heat_columns(double dt,double pan, bool separated,
        const double *axial,const double *lateral_x,const double *lateral_y,
        const double *area,const double *skin_h,const double *meat_h,
        const double *skin_air,const double *meat_air,
        const double *wall_pan,const double *wall_air,
        const double *capacity,const double *sauce,double *water,
        double *mobile,double *temp,double *peak,double *account) {
    constexpr int n=9*13, count=5*n;
    double flux[count]={};
    const double *g[3]={axial,lateral_x,lateral_y};
    const int stride[3]={1,65,5};
    for(int dir=0;dir<3;++dir) {
        int step=stride[dir], j=0;
        double q[count];
        for(int i=0;i<count-step;++i) {
            if((dir==0 && i%5==4)||(dir==2 && (i/5)%13==12))continue;
            q[i]=g[dir][j++]*(temp[i]-temp[i+step]);
            flux[i]-=q[i];
        }
        for(int i=0;i<count-step;++i) {
            if((dir==0 && i%5==4)||(dir==2 && (i/5)%13==12))continue;
            flux[i+step]+=q[i];
        }
    }
    double *section=account,*contact=section+count,*ev_skin=contact+n,*ev_flesh=ev_skin+n;
    for(int j=0;j<n;++j) {
        int i=5*j;
        double qs=area[j]*skin_h[j]*(pan-temp[i]), qf=area[j]*meat_h[j]*(pan-temp[i+4]);
        contact[j]=qs+qf;
        for(int l=i;l<i+5;++l) {
            section[l]=separated ? wall_pan[l]*(pan-temp[l]) : 0.;
            if(separated)flux[l]+=section[l]+wall_air[l]*(21.-temp[l]);
        }
        flux[i]+=qs+8.*area[j]*skin_air[j]*(21.-temp[i]);
        flux[i+4]+=qf+8.*area[j]*meat_air[j]*(21.-temp[i+4]);
        for(int k=0;k<5;++k) {
            int l=i+k, p=j*4+k-1;
            double energy=dt*flux[l];
            double excess=std::max(0.,energy+(temp[l]-99.5)*capacity[l]);
            double &reservoir=k ? mobile[p] : water[j];
            double evap=std::min(reservoir,excess/2.25e6);
            (k ? ev_flesh[p] : ev_skin[j])=evap;
            reservoir-=evap;
            temp[l]+=(energy-evap*2.25e6)/(capacity[l]+(k ? 0. : 2950.*sauce[j]));
            peak[l]=std::max(peak[l],temp[l]);
        }
    }
}

// Evaluate the same live Qhull triangulation. Bin the actual disk vertices
// once and visit only points inside each projected triangle's bounding box.
extern "C" void bowl_floor(int n,int faces,double radius,const double *xy,
        const double *q,const int *tri,double *out) {
    constexpr int bins=64;
    int heads[bins*bins];
    std::fill_n(heads,bins*bins,-1);
    auto cell=[radius](double x) {
        return std::clamp(int((1.+x/radius)*(bins/2)),0,bins-1);
    };
    int *next=new int[n];
    for(int i=0;i<n;++i) {
        const int k=cell(xy[i*2])+bins*cell(xy[i*2+1]);
        next[i]=heads[k]; heads[k]=i;
    }
    for(int j=0;j<faces;++j) {
        const double *a=q+3*tri[3*j],*b=q+3*tri[3*j+1],*c=q+3*tri[3*j+2];
        double ax=a[0]-c[0],ay=a[1]-c[1],bx=b[0]-c[0],by=b[1]-c[1];
        double det=ax*by-ay*bx;
        if(det==0.)continue;
        double u0=by/det,u1=-bx/det,v0=-ay/det,v1=ax/det;
        int left=cell(std::min({a[0],b[0],c[0]})), right=cell(std::max({a[0],b[0],c[0]}));
        int low=cell(std::min({a[1],b[1],c[1]})), high=cell(std::max({a[1],b[1],c[1]}));
        constexpr double eps=100*2.220446049250313e-16;
        for(int y=low;y<=high;++y)for(int x=left;x<=right;++x)
            for(int i=heads[x+bins*y];i>=0;i=next[i]) {
                double dx=xy[2*i]-c[0],dy=xy[2*i+1]-c[1];
                double u=u0*dx+u1*dy,v=v0*dx+v1*dy,w=1.-u-v;
                if(u>=-eps && v>=-eps && w>=-eps)
                    out[i]=std::min(out[i],u*a[2]+v*b[2]+w*c[2]);
            }
    }
    delete[] next;
}

// Same radius and piecewise-linear plate profile, on the transformed
// double vertices. Keep the BLAS rotation and the second measured pass.
extern "C" void dish_gap(int n,const double *w,const double *pos,
        const double *plate,double *gap) {
    for(int i=0;i<n;++i) {
        double x=(w[3*i]+pos[0])-plate[0], y=(w[3*i+1]+pos[1])-plate[1];
        double r=std::sqrt(x*x+y*y);
        double h=r<=.102?0.:(r<.132?(.008/(.132-.102))*(r-.102):
               (r<.151?((.017-.008)/(.151-.132))*(r-.132)+.008:.017));
        gap[i]=((w[3*i+2]+pos[2])-plate[2])-h;
    }
}

// Bake only the material-coordinate terms, before the first contact.
// No liquid, heat or other solver state is held here.
extern "C" void section_terms(int count,int rows,const Section *s,
        const double *levels,const double *wave,double *terms) {
    for(int l=0;l<rows;++l)for(int j=0;j<count;++j) {
        int i=l*count+j;
        auto &a=s[i];
        double *p=terms+5*i;
        double t=levels[l];
        p[0]=wave[l]*(.00040*a.bundle-.00055*a.partition+.00013*a.fibre+.00006*a.juice);
        p[1]=.00011*wave[l]*a.fibre;
        p[2]=clamp(.85+.08*a.bundle+.077*a.fibre+.041*a.juice-.17*a.partition,.39,1.13);
        p[3]=std::max(clamp((.142-t+.027*a.bundle)*17,0.,1.),.72*a.partition);
        p[4]=clamp((.066-t+.01*a.juice)*39,0.,1.);
    }
}

// Pack the full live PhysX buffers in-place. Work terms are still summed
// by NumPy, in the native controller's original row/component order.
extern "C" void bounded(int n,double *force,double *torque,const float *v,
        const double *limit,const double *turn,const unsigned *ix,
        float *forces,float *torques,double *power) {
    auto scale=[](const double *p,double bound) {
        double length=std::sqrt(p[0]*p[0]+p[1]*p[1]+p[2]*p[2]);
        return std::min(1.,bound/std::max(1.e-12,length));
    };
    for(int i=0;i<n;++i) {
        double a=scale(force+3*i,limit[i]),b=scale(torque+3*i,turn[i]);
        for(int j=0;j<3;++j) {
            int k=i*3+j;
            force[k]*=a;torque[k]*=b;
            forces[3*ix[i]+j]=force[k];
            torques[3*ix[i]+j]=torque[k];
            power[k]=force[k]*v[6*i+j]+torque[k]*v[6*i+j+3];
        }
    }
}

// Local compliance and normalized support. Sum the weighted areas in
// NumPy between these two passes to preserve the exact load distribution.
extern "C" void contact_shape(const double *local,const double *depth,
        double *sag,double *grid,double alignment,double bearing,
        double load,double relaxation) {
    constexpr int n=117;
    for(int i=0;i<n;++i) {
        double x=local[3*i], y=local[3*i+1], d=local[3*i+2]-.007;
        double inside=(x*x+y*y<.117*.117);
        double reach=(alignment>=0?.0045:.016)*bearing*clamp(.025/depth[i],.74,1.65);
        double target=clamp((d-.00015)/std::max(.65,std::abs(alignment)),-.0015,reach)*inside;
        target*=clamp((.055-d)/.012,0.,1.);
        if(load<=.02)target=0.;
        sag[i]+=(target*((alignment>0)-(alignment<0))-sag[i])*relaxation;
        double gap=d-sag[i]*alignment;
        grid[i]=d;grid[n+i]=gap;grid[2*n+i]=inside;
        grid[3*n+i]=inside*clamp(1.-gap/.0016,0.,1.);
    }
}
extern "C" void contact_boundary(double *grid,double load,double norm,
        double alignment,double film) {
    constexpr int n=117;
    for(int i=0;i<n;++i) {
        double gap=grid[n+i], inside=grid[2*n+i],prox=grid[3*n+i];
        double p=prox*std::max(0.,load)/norm;
        double wet=inside*clamp((film+.00055-gap)/.00055,0.,1.);
        double c=std::abs(alignment)*std::max(prox*clamp(p/150.,0.,1.),wet);
        double e=inside*std::abs(alignment)*clamp((.058-gap)/.024,0.,1.);
        double gas=e*(1.-c)*(18.+.030/std::max(.001,gap));
        grid[4*n+i]=p;grid[5*n+i]=c;grid[6*n+i]=e;
        grid[7*n+i]=c*(alignment>=0?690.:370.)+gas;
        grid[8*n+i]=1.-e;
    }
}

// Stable counting sort for the compact uint32 label range. Work is linear
// in pixels plus ID range. Only reorders indices, never depth or temperatures.
extern "C" int group_pixels(int n,int count,const unsigned *ids,
                             int *cursor,int *order,int *edges) {
    for(int i=0;i<n;++i)++cursor[ids[i]];
    int groups=0, offset=0;
    for(int j=0;j<count;++j) {
        int len=cursor[j];
        if(len)edges[groups++]=offset;
        cursor[j]=offset;
        offset+=len;
    }
    edges[groups]=offset;
    for(int i=0;i<n;++i)order[cursor[ids[i]]++]=i;
    return groups;
}

#include "raycast.hpp"

#include "contact.hpp"
