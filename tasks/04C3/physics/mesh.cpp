// Evaluation of close52 tissue fields. Inputs from bake.py are immutable rest coordinates.
// Fresh positions and colors. Independent disjoint ranges within each half.
#include <algorithm>
#include <cmath>
#include <vector>
#include <cstdint>
#include <cstring>
#include <immintrin.h>
using namespace std;
// tyu's AVX2 glibc math ABI. Double lanes, no fast-math or reassociation.
#if defined(__AVX2__) && __GLIBC_PREREQ(2,35)
#define GLIBC_LANES 1
extern "C" __m256d _ZGVdN4v_sin(__m256d);
extern "C" __m256d _ZGVdN4v_tanh(__m256d);
extern "C" __m256d _ZGVdN4vv_pow(__m256d,__m256d);
#endif
struct P { double x,y,z;
    P operator+(P b) const{return {x+b.x,y+b.y,z+b.z};}
    P operator-(P b) const{return {x-b.x,y-b.y,z-b.z};}
    P operator*(double s) const{return {x*s,y*s,z*s};}
};
struct V{float x,y,z;};
inline V narrow(P a){return {float(a.x),float(a.y),float(a.z)};}
inline double sat(double a){return max(0.,min(1.,a));}
inline double smooth(double a){a=sat(a);return a*a*(3-2*a);}
inline P mix(P a,P b,double k){return a+(b-a)*k;}
inline P get(const double *d){return {d[0],d[1],d[2]};}
constexpr double lip=.422;
struct Part{
    const double *rest;
    V *xyz,*rgb;
    int64_t n;
};
struct Half {
    int i,j,sign;
    double r,len,angle,ca,sa,q,gap,plane,wet,glaze,intensity,brown,facewet,sauce,facebrown;
    double tack,compact,gel,coag,crust,coat,turnC,turnS;
    P p,meat,offset,sp;
    bool bonded,inserting,spoon;
    double spoonC,spoonS;
    Half(int k,const double *d) {
        i=k;j=k/2;sign=i%2?-1:1;
        p=get(d);meat=get(d+3);sp=get(d+6);
        r=d[9];len=d[10];angle=d[11];ca=cos(angle);sa=sin(angle);
        q=d[12];gap=d[13];plane=d[14];wet=d[15];glaze=d[16];intensity=d[17];brown=d[18];
        facewet=d[19];sauce=d[20];facebrown=d[21];tack=d[22];compact=d[23];gel=d[24];
        coag=d[25];crust=d[26];coat=d[27];turnC=cos(d[28]);turnS=sin(d[28]);
        bonded=d[29];inserting=d[30];spoon=d[31];spoonC=cos(d[32]);spoonS=sin(d[32]);
        offset=unrot(meat-p);
    }
    double profile(double x)const{
        constexpr double u[]={0,.15,.36,.56,.71,.79,.86,.92,.967,.99,1};
        constexpr double y[]={.63,.71,.89,.995,1,.96,.866,.713,.47,.26,.008};
        int a=0;
        while(a<9 && x>u[a+1])++a;
        double f=y[a]+(y[a+1]-y[a])/(u[a+1]-u[a])*(x-u[a]);
        return r*f;
    }
    double radius(double x)const{
        return profile(x)*(1+.024*sin(7*x+2.2*j)+.014*sin(11*x-1.8*j));
    }
    double curve(double x)const{
        constexpr double bend[]={.0015,.0028,-.0012};
        return sign*(bend[j]*sin(x*M_PI)+.00065*sin(7*x+j));
    }
    P rot(P a)const{return {a.x,a.y*ca-a.z*sa,a.y*sa+a.z*ca};}
    P unrot(P a)const{return {a.x,a.y*ca+a.z*sa,-a.y*sa+a.z*ca};}
    void drape(double x,double y,double a,double &dz,double &scale)const{
        if(!q){dz=0;scale=1;return;}
        double s=sin(x*M_PI),side=clamp(y/.022,-1.,1.);
        dz=q*max(0.,-ca)*(.966+.043*sin(1.83*i+2.1*x))*
            ((.98*gap+.93*(r-a))*smooth((.617-x)/.555)+.00079*sin(13*x+1.37*i)*s*s);
        scale=1+q*(.061*sin(6*x+1.27*i)*side+.044*sin(11*x+i)*side*side)-
              q*(.45+.12*sin(2.4*i))*pow(sat((x-.80)/.20),1.4);
    }
    P tissue(double x,double y,double z,double a)const{
        double dz,scale;drape(x,y,a,dz,scale);
        return p+rot({(x-.5)*len*(1-.033*q),y,dz+scale*z});
    }
    P fruit(double x,double y,double z,int upper)const{
        return tissue(x,(y+curve(x))*(1-.032*q),z*(1-.07*q)+gap*smooth((x-.5)/.172)*upper,radius(x));
    }
    // All vertices across one ring have identical axial coordinate. Evaluate
    // its bend, axial compression and opening once, from *this* solved half.
    struct Ring{
        double x=-1,along,center,open,dz,left,right,taper;
    };
    P fruit_row(Ring &a,double x,double y,double z,int upper)const{
        if(a.x!=x){
            a.x=x;a.along=(x-.5)*len*(1-.033*q);
            a.center=curve(x);a.open=gap*smooth((x-.5)/.172)*upper;
            if(q){
                double s=sin(x*M_PI);
                a.dz=q*max(0.,-ca)*(.966+.043*sin(1.83*i+2.1*x))*
                    ((.98*gap+.93*(r-radius(x)))*smooth((.617-x)/.555)+.00079*sin(13*x+1.37*i)*s*s);
                a.left=.061*sin(6*x+1.27*i);a.right=.044*sin(11*x+i);
                a.taper=q*(.45+.12*sin(2.4*i))*pow(sat((x-.80)/.20),1.4);
            }
        }
        y=(y+a.center)*(1-.032*q);
        z=z*(1-.07*q)+a.open;
        if(q){
            double side=clamp(y/.022,-1.,1.);
            z=a.dz+(1+q*(a.left*side+a.right*side*side)-a.taper)*z;
        }
        return p+rot({a.along,y,z});
    }
    V bear(P v)const{
        if(plane>0){
            const double z0=plane+.000017;
            double u=(v.z-z0)/.00017;
            // Beyond 40 widths the correction is below 8e-22 m, lost
            // even in the double addition at the support surface.
            v.z=z0+.00017*(max(0.,u)+(abs(u)>40 ? 0. : log1p(exp(-abs(u)))));
        }
        return narrow(v);
    }
    P skin(const double *d,int upper)const{
        double rad=d[1]+d[4]+q*d[5]+wet*d[6];
        return fruit(d[0],rad*d[2],rad*d[3],upper);
    }
    V pocket(P v)const{
        P out=meat+v;
        if(bonded || inserting){
            double x=.521+.437*sat((sat(.5+(offset.x+v.x)/len)-.521)/.437),a=radius(x);
            double w=clamp(.977*tanh((offset.y+v.y)/.0152)/.87,-.98,.98);
            double dz=offset.z-(.008+gap*.5);
            double z=.008+.984*sat(.5+(v.z+dz)/(.019-.002*gel));
            double yy=(w*a*cos(lip)+curve(x))*(1-.032*q);
            P seated=tissue(x,yy,a*sin(lip)*(1-.07*q)+z*gap*smooth((x-.5)/.172),a);
            if(bonded)out=seated;
            else{
                double align=sat(1.-abs(offset.x-.24*len)/.009)*sat(1.-max(0.,abs(dz)-.003)/.009);
                out=mix(out,seated,smooth((.043-abs(offset.y))/.038)*align);
            }
        }
        if(spoon){
            P l=out-sp;
            double x=l.x*spoonC+l.y*spoonS,y=-l.x*spoonS+l.y*spoonC;
            double rho=hypot(x/.01955,y/.01173),m=min(1.,rho);
            double seat=-.00225+.00305*m*m-.010*max(0.,rho-1.052);
            double handle=.0002+.133*(x-.019)+.0018-1.55*max(0.,abs(y)-.0018);
            out.z+=max(0.,max(seat,(x>.0175 && x<.042)?handle:-.03)+.000065-l.z);
        }
        return narrow(out);
    }
    void shell(Part *fields)const{
        // Same order as the immutable coordinate blocks returned by basis().
        for(int k=0;k<3;k++){
            auto &a=fields[k];auto d=a.rest;
            Ring row;
            for(int h=0;h<a.n;h++,d+=12){
                double rad=d[1]+d[4]+q*d[5]+wet*d[6];
                a.xyz[h]=bear(fruit_row(row,d[0],rad*d[2],rad*d[3],k==2));
                a.rgb[h]=narrow(mix(get(d+9),{.161,.033,.006},sat(glaze*(.085+d[7]*intensity)+brown*.14))*d[8]);
            }
        }
        auto &dew=fields[4];
        for(int h=0;h<dew.n;h+=60){
            P center=skin(fields[3].rest+h/60*12,1);
            for(int l=h;l<h+60;l++)dew.xyz[l]=bear(center+rot(get(dew.rest+3*l)*wet));
        }
        auto &face=fields[5];
        Ring cut;
        auto height=[&](const double *d){return (d[3]+q*d[4]-facewet*.00015*d[5]+.00052*sauce*d[6])*d[2];};
        for(int h=0;h<face.n;h++){
            auto d=face.rest+h*15;
            face.xyz[h]=bear(fruit_row(cut,d[0],d[1],height(d),0));
            double crust=sat(facebrown*d[7]);
            P c=mix(get(d+12),{.88,.471,.083},q*.75);
            c=mix(c,{.435,.088,.009},crust);
            c=mix(c,{.131,.021,.002},sat((crust+d[8]-.95)*1.95));
            c=mix(c,{.48,.092,.008},sauce*sat(d[9]));
            c=mix(c,{.096,.011,.001},sauce*sat((d[6]-.24)*1.22));
            c=mix(c,{.822,.336,.026},sauce*sat((-.41-d[6])*1.26));
            face.rgb[h]=narrow(mix(c,{.13,.016,.002},q*d[10])*d[11]);
        }
        auto &seeds=fields[7];
        for(int h=0;h<seeds.n;h+=54){
            auto d=fields[6].rest+3*(h/54);
            P center=fruit(d[0],d[1],height(face.rest+15*int(d[2]))-.00006,0);
            for(int l=h;l<h+54;l++){
                P a=get(seeds.rest+l*3);
                seeds.xyz[l]=bear(center+(abs(ca)>.98?a:rot(a)));
            }
        }
        for(int k=8;k<11;k++){
            auto &a=fields[k];
            Ring row;
            P c=k==8?mix({.7,.689,.29},{.41,.22,.06},q):mix({.76,.747,.385},{.47,.192,.067},q);
            for(int h=0;h<a.n;h++){
                auto d=a.rest+4*h;
                a.xyz[h]=bear(fruit_row(row,d[0],d[1],d[2],k==10));a.rgb[h]=narrow(c*d[3]);
            }
        }
        auto &flour=fields[12];
        for(int h=0;h<flour.n;h+=35){
            auto d=fields[11].rest+3*(h/35);
            P center=fruit(d[0],d[1],d[2],0);
            for(int l=h;l<h+35;l++)flour.xyz[l]=bear(center+get(flour.rest+l*3));
        }
    }
    // Only fully seated material without steel contact uses this four-lane
    // evaluation of pocket(). The spoon and partially inserted seam use the
    // complete scalar branch above, including slip and lip clearance.
#ifdef GLIBC_LANES
    void seated4(const P *v,V *out)const{
        using Q=__m256d;
        auto splat=[](double x){return _mm256_set1_pd(x);};
        auto limit=[&](Q x,double a=0.,double b=1.){
            return _mm256_max_pd(splat(a),_mm256_min_pd(splat(b),x));
        };
        auto ease=[&](Q x){x=limit(x);return x*x*(3.-2.*x);};
        auto wave=[](Q x){return _ZGVdN4v_sin(x);};
        Q vx,vy,vz,a;
        for(int k=0;k<4;k++){vx[k]=v[k].x;vy[k]=v[k].y;vz[k]=v[k].z;}
        Q x=.521+.437*limit((limit(.5+(offset.x+vx)/len)-.521)/.437);
        for(int k=0;k<4;k++)a[k]=profile(x[k]);
        a*=1.+.024*wave(7.*x+2.2*j)+.014*wave(11.*x-1.8*j);
        Q w=limit(.977*_ZGVdN4v_tanh((offset.y+vy)/.0152)/.87,-.98,.98);
        Q z=.008+.984*limit(.5+(vz+(offset.z-(.008+gap*.5)))/(.019-.002*gel));
        Q s=wave(x*M_PI);
        constexpr double bend[]={.0015,.0028,-.0012};
        Q y=(w*a*cos(lip)+double(sign)*(bend[j]*s+.00065*wave(7.*x+double(j))))*(1.-.032*q);
        z=a*sin(lip)*(1.-.07*q)+z*gap*ease((x-.5)/.172);
        if(q){
            Q side=limit(y/.022,-1.,1.);
            Q dz=q*max(0.,-ca)*(.966+.043*wave(1.83*i+2.1*x))*
                ((.98*gap+.93*(r-a))*ease((.617-x)/.555)+.00079*wave(13.*x+1.37*i)*s*s);
            Q scale=1.+q*(.061*wave(6.*x+1.27*i)*side+.044*wave(11.*x+double(i))*side*side)-
                   q*(.45+.12*sin(2.4*i))*_ZGVdN4vv_pow(limit((x-.80)/.20),splat(1.4));
            z=dz+scale*z;
        }
        Q X=p.x+(x-.5)*len*(1.-.033*q),Y=p.y+(y*ca-z*sa),Z=p.z+(y*sa+z*ca);
        for(int k=0;k<4;k++)out[k]=narrow({X[k],Y[k],Z[k]});
    }
#endif
    void fill(Part &part,int field,int lo,int hi)const{
        auto point=[&](int h,P &v){
            if(field==13){
                auto &pork=part;
                auto d=pork.rest+h*18;
                double rad=1+.125*tack-.19*gel;
                double x=((1+compact*.34)*d[0]+tack*d[3]+rad*d[6])*(1-.21*tack)*(1-.068*gel);
                double y=(d[1]*(1-.17*tack)+tack*d[4]+rad*d[7])*(1-.12*tack)*(1-.068*gel);
                double z=(d[2]*(1-.24*compact)+tack*d[5]+rad*d[8])*(1-.068*gel);
                v={x*turnC-y*turnS,x*turnS+y*turnC,z};
                P cook=mix(get(d+15),{.212,.048,.009},crust*d[9]);
                cook=mix(cook,{.225,.042,.004},coat*d[10]);
                pork.rgb[h]=narrow(mix(get(d+12),cook,coag)*d[11]);
            }else if(field==14){
                auto &matrix=part;
                auto d=matrix.rest+h*18;
                double taper=d[3]*(d[4]-(.043+.085*crust)*d[5]);
                P local={(.026+.015*compact)*d[0]+.00137*d[1]+gel*d[2],
                    (.0145+.0039*compact+.0018*gel*sin(i*1.49))*taper*d[6]+.00049*d[8],
                    .0105*taper*d[7]+.00047*d[1]};
                v=local*tack*(1-.054*gel);
                P curd=mix(get(d+15),{.159,.031,.006},crust*d[9]);
                P c=mix(get(d+12),curd,coag)*((1-.49*d[5]*(.34+.66*crust))*d[10]);
                matrix.rgb[h]=narrow(mix(c,{.317,.071,.006},coat*d[11]));
            }else v=get(part.rest+3*h);
        };
        int h=lo;
#ifdef GLIBC_LANES
        if(bonded && !spoon)for(;h+4<=hi;h+=4){
            P v[4];
            for(int k=0;k<4;k++)point(h+k,v[k]);
            seated4(v,part.xyz+h);
        }
#endif
        for(;h<hi;h++){
            P v;point(h,v);part.xyz[h]=pocket(v);
        }
    }
};
struct Block {
    const V *p; const int *f; V *norm,*bounds; int64_t n,m;
    const V *color,*prevP,*prevColor;
    uintptr_t changedP,changedColor;
};
static_assert(sizeof(V)==3*sizeof(float) && sizeof(Block)==11*sizeof(uintptr_t));
static void attributes(int n,Block *list){
    #pragma omp for schedule(dynamic)
    for(int i=0;i<n;i++){
        auto &b=list[i];auto p=b.p;
        // Values are newly solved at full resolution. Elide only byte-identical
        // USD edits, comparing the exact float32 attributes in parallel.
        b.changedColor=!b.prevColor || memcmp(b.color,b.prevColor,b.n*sizeof(V));
        b.changedP=!b.prevP || memcmp(p,b.prevP,b.n*sizeof(V));
        if(!b.changedP)continue;
        if(b.norm){
            vector<P> a(b.n);
            auto diff=[&](int j,int k){return V{p[j].x-p[k].x,p[j].y-p[k].y,p[j].z-p[k].z};};
            for(int j=0;j<b.m;j++){
                auto f=b.f+4*j;
                V x=diff(f[2],f[0]),y=diff(f[3],f[1]);
                P d={x.y*y.z-x.z*y.y,x.z*y.x-x.x*y.z,x.x*y.y-x.y*y.x};
                for(int k=0;k<4;k++)a[f[k]]=a[f[k]]+d;
            }
            for(int j=0;j<b.n;j++){
                auto u=a[j];double s=max(1.e-15,sqrt(u.x*u.x+u.y*u.y+u.z*u.z));
                b.norm[j]=narrow({u.x/s,u.y/s,u.z/s});
            }
        }
        V lo=p[0],hi=lo;
        for(int j=1;j<b.n;j++){
            lo.x=min(lo.x,p[j].x);lo.y=min(lo.y,p[j].y);lo.z=min(lo.z,p[j].z);
            hi.x=max(hi.x,p[j].x);hi.y=max(hi.y,p[j].y);hi.z=max(hi.z,p[j].z);
        }
        b.bounds[0]=lo;b.bounds[1]=hi;
    }
}
extern "C" void geometry(int n,Block *list,const double *controls,Part *parts){
    if(!parts){
        #pragma omp parallel num_threads(2)
        {attributes(n,list);}
        return;
    }
    // One worker team covers the six fruits and all filling components.
    // Split long bonded grids so a single slow portion never serializes
    // the rest. The only cross-range dependency is the normal calculation.
    struct Range {int i,k,lo,hi;};
    vector<Range> ranges;
    vector<Half> halves;
    for(int i=0;i<6;++i){
        halves.emplace_back(i,controls+33*i);
        for(int k=13;k<17;k++){
            int count=parts[17*i+k].n;
            for(int lo=0;lo<count;lo+=2048)ranges.push_back({i,k,lo,min(lo+2048,count)});
        }
    }
    int total=ranges.size();
    #pragma omp parallel num_threads(10)
    {
        #pragma omp for schedule(dynamic) nowait
        for(int i=0;i<6;i++)halves[i].shell(parts+17*i);
        #pragma omp for schedule(dynamic)
        for(int j=0;j<total;j++){
            auto r=ranges[j];
            halves[r.i].fill(parts[17*r.i+r.k],r.k,r.lo,r.hi);
        }
        attributes(n,list);
    }
}
// Independent inverse map of the actual float32 display vertices into the gap.
extern "C" void clearance(const double *controls,Part *parts,double *out){
    #pragma omp parallel for num_threads(4)
    for(int i=0;i<6;i++){
        Half h(i,controls+33*i);
        double outside=0,minclear=100,end=100;
        int total=0;
        for(int k=0;k<4;k++){
            const auto &block=parts[4*i+k];
            total+=block.n;
            for(int j=0;j<block.n;j++){
                auto v=block.xyz[j];P local=h.unrot(P{v.x,v.y,v.z}-h.p);
                double x=.5+local.x/(h.len*(1-.033*h.q)),a=h.radius(x),dz,scale;
                h.drape(x,local.y,a,dz,scale);
                double z=(local.z-dz)/scale,y=local.y/(1-.032*h.q)-h.curve(x);
                double low=a*sin(lip)*(1-.07*h.q);
                double clear=min({(x-.5)*h.len,(1-x)*h.len,a*cos(lip)-abs(y),z-low,low+h.gap*smooth((x-.5)/.172)-z});
                minclear=min(minclear,clear);end=min(end,(1-x)*h.len);
                outside+=clear<-.00002;
            }
        }
        out[i*4]=total;out[i*4+1]=outside;out[i*4+2]=minclear;out[i*4+3]=end;
    }
}
