// Local sector deformation and pigmentation at the existing sensor tessellation.
// The mechanical solver, bulk contact meshes and recipe remain separate.
#include <algorithm>
#include <cmath>
static inline double sat(double x) {return std::clamp(x,0.,1.);}
static inline double sq(double x) {return x*x;}
static inline double porcelain(double r){
    if(r<=.066) return .005+(.007-.005)/.066*r;
    if(r<=.078) return .007+(.015-.007)/.012*(r-.066);
    if(r<=.090) return .015+(.030-.015)/.012*(r-.078);
    if(r<=.096) return .030+(.048-.030)/.006*(r-.090);
    return .048;
}
// Only the optical pigment calculation uses vector transcendental
// functions. Keep geometry, force, contact, heat and all reductions in
// their original precision/order. Four independent material sites per call.
#if defined(__AVX2__) && defined(__GLIBC__) && defined(__x86_64__)
#include <immintrin.h>
extern "C" __m256d _ZGVdN4v_sin(__m256d);
extern "C" __m256d _ZGVdN4v_cos(__m256d);
namespace {
inline __m256d vs(__m256d v){return _ZGVdN4v_sin(v);}
inline __m256d vc(__m256d v){return _ZGVdN4v_cos(v);}
inline void pigment(const double* b,const double* noise,double* tex,int n,
                    const double* s,double shade,bool upper){
    auto phase=_mm256_set1_pd(s[0]);
    for(int i=0;i<n;i+=4,b+=24,tex+=16,noise+=4){
        auto axis=[&](int k){
            auto p=b+k;
            return _mm256_set_pd(p[18],p[12],p[6],p[0])+s[2]*
                   _mm256_set_pd(p[21],p[15],p[9],p[3]);
        };
        auto x=axis(0),y=axis(1);
        auto vein=vs(1360.*y+1.9*vs(92.*x+phase)+phase);
        auto pulp=vs(421.*x+phase+2.*vs(438.*y))*vs(579.*y+phase);
        auto a=.42+.22*vs(136.*x+phase)+.16*vc(y*350.)+.1*vein+.10*pulp;
        auto d=_mm256_max_pd(_mm256_setzero_pd(),_mm256_min_pd(_mm256_set1_pd(1.),
            .51+.28*vein+.24*pulp+.12*vs(230.*x+phase)));
        auto h=upper?.66+.23*vs(211.*x+302.*y)+.11*vc(367.*x-94.*y+s[26]):_mm256_setzero_pd();
        auto v=shade+.047*vein+.047*pulp+_mm256_loadu_pd(noise);
        auto lo=_mm256_unpacklo_pd(a,d),hi=_mm256_unpackhi_pd(a,d);
        auto u=_mm256_unpacklo_pd(h,v),w=_mm256_unpackhi_pd(h,v);
        _mm256_storeu_pd(tex,   _mm256_permute2f128_pd(lo,u,0x20));
        _mm256_storeu_pd(tex+4, _mm256_permute2f128_pd(hi,w,0x20));
        _mm256_storeu_pd(tex+8, _mm256_permute2f128_pd(lo,u,0x31));
        _mm256_storeu_pd(tex+12,_mm256_permute2f128_pd(hi,w,0x31));
    }
}
}
#endif
extern "C" void sectors(int m, const double* basis, const double* state,
    const double *noise, const double* rho, const double* corner, double shade,
    int upper, double* v,double* col,double* glass,double* glaze,
    const unsigned char* mode,double* pattern) {
    constexpr double pale[]={.801,.814,.476}, gold[]={.84,.622,.319}, discolor[]={.209,.27,.179},
        tone[]={.855,.644,.273}, amberTint[]={.42,.43,.213},
        fibers[]={.043,.053,.029}, serum[]={.07,.15,.22};
    #pragma omp parallel for schedule(static) num_threads(6)
    for(int q=0;q<48;++q){
        // Only the private double workspace is updated in place. Packed
        // RGB, geometry and fields of every exposure are independent.
        if(!mode[q])continue;
        const double* s=state+32*q;
        double phase=s[0],soft=s[1],strain=s[2],film=s[3],wet=sat(film/.98);
        double soften=soft*sat(film/1.9),depth=std::min(.00088,.00029*film);
        double co=s[4],si=s[5],take=s[21],loss=s[22],load=s[23];
        int filled=0;
#if defined(__AVX2__) && defined(__GLIBC__) && defined(__x86_64__)
        if(mode[q]==2 && !s[31]){
            filled=m&~3;
            pigment(basis+6*q*m,noise+q*m,pattern+4*q*m,filled,s,shade,upper);
        }
#endif
        for(int i=0;i<m;++i) {
            int l=q*m+i,idx=3*l;
            double x,y,z;
            if(s[31]){
                const double* b=basis+3*l;
                double u=b[0]*s[27]-b[1]*s[28],v0=b[0]*s[28]+b[1]*s[27];
                x=u*s[29]+b[2]*s[30];
                z=-u*s[30]+b[2]*s[29];
                y=v0*s[29]-z*s[30];
                z=v0*s[30]+z*s[29];
            }else{
                const double* b=basis+6*l;
                x=b[0]+strain*b[3];y=b[1]+strain*b[4];z=b[2]+strain*b[5];
            }
            double xx=x*co-y*si+s[6],yy=x*si+y*co+s[7],zz=z+s[8];
            double p[]={xx*s[9]+yy*s[10]+zz*s[11]+s[18],xx*s[12]+yy*s[13]+zz*s[14]+s[19],
                        xx*s[15]+yy*s[16]+zz*s[17]+s[20]};
            if(take){
                double floor=porcelain(std::sqrt(sq(p[0]-s[24])+sq(p[1]-s[25])));
                double thin=sat(std::abs(x)/.036);
                double crease=std::sin(460*x+phase+1.5*std::sin(5*rho[i]+phase));
                double sag=std::pow(thin,1.67)*(.003+.003*load+.0017*std::sin(phase+127*x));
                double pulp=loss*(.00122*std::cos(178*x+phase+3*rho[i])+.00049*crease);
                p[0]+=pulp*std::sin(phase)-.042*corner[i]*loss*(p[0]-s[18]);
                p[1]+=pulp*std::cos(phase)-.042*corner[i]*loss*(p[1]-s[19]);
                double dz=loss*(-sag-(.31*corner[i]+.037*load)*(p[2]-s[20]))+.61*pulp;
                p[2]=std::max(floor+.00006,p[2]+dz);
            }
            double* texture=pattern+4*l;
            if(mode[q]==2 && i>=filled){
                double vein=std::sin(1360*y+1.9*std::sin(92*x+phase)+phase);
                double pulp=std::sin(421*x+phase+2*std::sin(438*y))*std::sin(579*y+phase);
                texture[0]=.42+.22*std::sin(136*x+phase)+.16*std::cos(y*350)+.1*vein+.10*pulp;
                texture[1]=sat(.51+.28*vein+.24*pulp+.12*std::sin(230*x+phase));
                texture[2]=upper ? .66+.23*std::sin(211*x+302*y)+.11*std::cos(367*x-94*y+s[26]):0.;
                texture[3]=shade+.047*vein+.047*pulp+noise[l];
            }
            double amber=wet*texture[0],d=texture[1],glazing=depth*texture[2];
            double amber2=sat(.33*amber+.63*(1-d));
            for(int k=0;k<3;++k) {
                double c=((1-soft)*pale[k]+soft*gold[k]-amber*discolor[k])*texture[3];
                c=(1-soften)*c+soften*(tone[k]-amber2*amberTint[k]);
                // Effective scattering in the cut cells. Retain the same
                // longitudinal fibre pattern on one opaque boundary.
                double scatter=(c*(-.08+.32*d)+fibers[k])*.28*soften;
                v[idx+k]=p[k];col[idx+k]=c+scatter;
                if(upper){
                    glass[idx+k]=p[k]+s[11+3*k]*glazing;
                    glaze[idx+k]=c*(1-.55*amber2*serum[k])+scatter;
                }
            }
        }
    }
}

// Expand each aggregate at its measured centre and radius. Local fracture
// shape, pore walls, parent indices and triangle winding are unchanged.
extern "C" void particles(int n,int m,int nh,const double* p,const double* r,const double* rgb,
    const double* local,const double* shade,const double* coat,const int* tri,const int* parent,
    const int* thermal,const double* origin,float* out,float* color,int* owner,double* support) {
    const auto point=[&](int idx,int k){return p[3*(idx/m)+k]+local[3*idx+k]*r[3*(idx/m)+k];};
    const auto emit=[&](int j,int k,double x,double c){
        if(support)support[3*j+k]=x;
        out[3*j+k]=float(x+origin[k]);color[3*j+k]=float(std::clamp(c,.002,1.));
    };
    #pragma omp parallel for num_threads(4) schedule(static) if(n>50)
    for(int i=0;i<n;++i){
        for(int j=i*m;j<(i+1)*m;++j){
            for(int k=0;k<3;++k)emit(j,k,point(j,k),(rgb[3*i+k]*shade[j])*coat[3*j+k]);
            owner[j]=thermal[i];
        }
    }
    #pragma omp parallel for num_threads(4) schedule(static) if(n>50)
    for(int i=0;i<nh;++i) {
        constexpr double tint[]={.41,.33,.26};
        double a[3][3],mid[3],u[3],v[3],normal[3];
        for(int k=0;k<3;++k){
            for(int j=0;j<3;++j)a[j][k]=point(tri[3*i+j],k);
            mid[k]=((a[0][k]+a[1][k])+a[2][k])/3;
            u[k]=a[1][k]-a[0][k];v[k]=a[2][k]-a[0][k];
        }
        for(int k=0;k<3;++k)normal[k]=u[(k+1)%3]*v[(k+2)%3]-u[(k+2)%3]*v[(k+1)%3];
        double len=std::max(1e-12,std::sqrt(sq(normal[0])+sq(normal[1])+sq(normal[2])));
        double depth=std::min(.00127,.39*std::sqrt(sq(u[0])+sq(u[1])+sq(u[2])));
        for(int j=0;j<3;++j){
            int idx=n*m+3*i+j;
            for(int k=0;k<3;++k)emit(idx,k,mid[k]+.51*(a[j][k]-mid[k])-depth*(normal[k]/len),
                                  rgb[3*parent[i]+k]*tint[k]);
            owner[idx]=thermal[parent[i]];
        }
    }
}

// The same PCG64 draws are supplied by NumPy, independently for each packet.
extern "C" void relief(int n,int m,const double* vertices,const double* yaw,const double* variation,
    const double* phase,const double* grains,const double* stretch,const double* tilt,
    double* local,double* shade,double* coat) {
    constexpr double loss[]={.07,.25,.41};
    #pragma omp parallel for num_threads(6) schedule(static) if(n*m>9000)
    for(int i=0;i<n;++i){
        const double a=phase[i],b=phase[n+i],c=phase[2*n+i],d=phase[3*n+i];
        const double C=std::cos(tilt[i]),S=std::sin(tilt[i]),cy=std::cos(yaw[i]),sy=std::sin(yaw[i]);
        for(int j=0;j<m;++j){
            int k=i*m+j;
            double v[3],ridge_scale=1-std::pow(std::abs(vertices[3*j+2]),3);
            for(int h=0;h<3;++h)v[h]=vertices[3*j+h]+variation[3*k+h]*.145*ridge_scale;
            double r=std::sqrt(sq(v[0])+sq(v[1])+sq(v[2]));
            double x=v[0]/r,y=v[1]/r,z=v[2]/r;
            double cleft=sq(sq(std::max(0.,std::cos(4.2*x+3.5*z+a+std::sin(4*y+b)))));
            double ridge=std::cos(5.2*y-1.2*z+b)*std::sin(5*z+2*x+c);
            double grit=grains[k],cavity=sat((-grit-.47)*2.3);
            double scale=1+.22*ridge-.32*cleft+.135*grit-.15*cavity;
            double X=std::copysign(std::pow(std::abs(x),.79),x)*scale+.31*z*std::cos(c);
            double Y=std::copysign(std::pow(std::abs(y),.79),y)*scale+.28*x*std::sin(d);
            double Z=std::copysign(std::pow(std::abs(z),.79),z)*scale*stretch[i];
            const double yy=Y*C-Z*S;
            local[3*k]=X*cy-yy*sy;local[3*k+1]=yy*cy+X*sy;local[3*k+2]=Z*C+Y*S;
            shade[k]=1+.29*grit+.21*ridge-.20*cleft-.14*cavity;
            for(int h=0;h<3;++h)coat[3*k+h]=1-sat(.5*ridge+.65*cleft)*loss[h];
        }
    }
}

extern "C" void limits(const float *v, int n, float* result) {
    for(int j=0;j<3;++j)result[j]=result[3+j]=v[j];
    for(int i=1;i<n;++i)for(int j=0;j<3;++j) {
        result[j]=std::min(result[j],v[3*i+j]);result[3+j]=std::max(result[3+j],v[3*i+j]);
    }
}


// Avoid three full float64 meshes in the conversion path. Input buffers
// stay available at their original precision for glaze and cream support.
extern "C" void skin_pack(int n,const double* p,const double* pigment,
                           const double* origin,float* v,float* c) {
    #pragma omp parallel for num_threads(6) schedule(static) if(n>30000)
    for(int i=0;i<n;++i)for(int k=0;k<3;++k){
        v[3*i+k]=float(p[3*i+k]+origin[k]);
        c[3*i+k]=float(std::clamp(pigment[3*i+k],.002,1.));
    }
}

// Same exposed newborn chips, transfer functions and pore-wall samples.
// The immutable columns in crag.py are generated once in original draw order.
extern "C" void coating_state(int n,int m,int s,const double* state,
    const double* grist,const double* fines,const double* rind,double* a,double* b,double* c) {
    constexpr double baked[]={.286,.078,.009},tint[]={.11,.23,.41};
    for(int i=0;i<n;++i){
        auto g=grist+13*i, p=state+16*int(g[0]);
        double edge=sat(p[14]*g[11]*(1-.35*p[15]));
        double scale=std::cbrt(sat(5*p[13]-g[10]));
        for(int k=0;k<3;++k){
            a[i*3+k]=p[k]+p[3+k]*g[1+k]*g[4];
            a[(i+n)*3+k]=g[5]*p[12]*g[6+k]*g[9]*scale;
            a[(i+2*n)*3+k]=(p[6+k]*(1-edge)+baked[k]*edge)*g[12]*(1-edge*tint[k]);
        }
    }
    for(int i=0;i<m;++i){
        auto g=fines+8*i;
        auto p=a+3*int(g[0]);
        for(int k=0;k<3;++k){
            b[i*3+k]=p[k]+p[3*n+k]*g[1+k]*.91;
            b[(i+m)*3+k]=p[3*n+k]*g[4+k];
            b[(i+2*m)*3+k]=p[6*n+k]*g[7];
        }
    }
    for(int i=0;i<s;++i){
        auto g=rind+9*i, p=state+16*int(g[0]);
        for(int k=0;k<3;++k){
            c[i*3+k]=p[k]+p[3+k]*g[1+k]*g[4];
            c[(i+s)*3+k]=g[5+k];
            c[(i+2*s)*3+k]=p[9+k]*g[8];
        }
    }
}

// The same eight stations and seeded bundle widths on each upper cut
// surface, evaluated in a single pass without advanced indexing copies.
extern "C" void bundles(int n,int rows,int cols,const double* glass,const double* glaze,
        const double* axis,const double* soft,const double* samples,const double* stations,
        double* points,double* colors){
    #pragma omp parallel for num_threads(6) schedule(static) if(n>500)
    for(int i=0;i<n;++i){
        auto s=samples+i*6;
        int q=int(s[0]), first=(q*rows+int(s[1]))*cols+int(s[2]);
        for(int j=0;j<8;++j){
            auto z=stations+3*j;
            int cell=first+int(std::nearbyint(z[0]*s[3]))*cols;
            double w=.13*z[1]*soft[q];
            for(int k=0;k<3;++k){
                double a=glass[3*cell+k],across=glass[3*cell+3+k]-a;
                double center=a+(s[4]+z[2])*across;
                int at=(i*8+j)*9+k;
                points[at]=center-w*across;
                points[at+3]=center+axis[q*3+k]*.00017*z[1]*soft[q];
                points[at+6]=center+w*across;
                colors[at]=colors[at+3]=colors[at+6]=glaze[3*first+k]*s[5];
            }
        }
    }
}
