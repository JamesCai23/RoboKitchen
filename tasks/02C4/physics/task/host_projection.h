// The host stores a four-lane signed impulse in a single AVX2 register.
// Lanes 0..2 are position, lane 3 unused. Bounds on the input to the
// fast rounding path give binary64 a unit spacing around the bias.
// Use the scalar path outside this range. No fast-math or reassociation.
struct alignas(32) Displacement {
    __m256i xyz;
    inline void add(__m256d p,double fraction) {
        auto impulse=p*_mm256_set1_pd(fraction);
        auto bias=_mm256_set1_pd(0x1.8p52);
        auto bits=_mm256_castpd_si256(impulse+bias);
        xyz=_mm256_add_epi64(xyz,_mm256_sub_epi64(bits,_mm256_castpd_si256(bias)));
    }
    inline VecSum sum()const{return {U(xyz[0]),U(xyz[1]),U(xyz[2])};}
};
inline void distribute(State &s,int i,Displacement* offset){
    auto &p=s.contact.pair[i];
    auto v=s.contact.delta[i];
    if(!v.sq())return;
    const U *w=s.weight;
    double a=value(w[p.i])*(1-p.t)+value(w[p.i+1])*p.t;
    double b=value(w[p.j])*(1-p.u)+value(w[p.j+1])*p.u;
    v=v*(1./max(1.,.64*(a+b)*p.w));
    // Contact gaps and position corrections are in metres.
    if(v.sq()>=100.){
        auto slow=[&](int j,double coefficient){
            VecSum u{};u.add(v*coefficient);
            offset[j].xyz=_mm256_add_epi64(offset[j].xyz,_mm256_set_epi64x(0,u.z,u.y,u.x));
        };
        slow(p.i,1-p.t);slow(p.i+1,p.t);slow(p.j,p.u-1);slow(p.j+1,-p.u);
    }else{
        __m256d q=_mm256_setr_pd(v.x,v.y,v.z,0)*_mm256_set1_pd(0x1p44);
        offset[p.i].add(q,1-p.t);offset[p.i+1].add(q,p.t);
        offset[p.j].add(q,p.u-1);offset[p.j+1].add(q,-p.u);
    }
}

// Four independent contact constraints per instruction. Algebraic order is
// identical to State::propose(refine=0). No horizontal floating reductions.
using D=__m256d;
static inline D splat(double x){return _mm256_set1_pd(x);}
static inline D select4(D condition,D yes,D no){return _mm256_blendv_pd(no,yes,condition);}
struct Four {
    D x,y,z;
    Four operator+(Four a)const{return {x+a.x,y+a.y,z+a.z};}
    Four operator-(Four a)const{return {x-a.x,y-a.y,z-a.z};}
    Four operator*(D s)const{return {x*s,y*s,z*s};}
    D dot(Four a)const{return x*a.x+y*a.y+z*a.z;}
    Four cap(D d,D live)const{
        D len2=dot(*this);
        D mask=_mm256_and_pd(live,_mm256_cmp_pd(len2,d*d,_CMP_GT_OQ));
        if(!_mm256_movemask_pd(mask))return *this;
        D scale=d/_mm256_sqrt_pd(select4(mask,len2,splat(1)));
        return *this*select4(mask,scale,splat(1));
    }
    V lane(int k)const{return {x[k],y[k],z[k]};}
};
static inline Four gather4(const V&a,const V&b,const V&c,const V&d){
    return {_mm256_setr_pd(a.x,b.x,c.x,d.x),_mm256_setr_pd(a.y,b.y,c.y,d.y),_mm256_setr_pd(a.z,b.z,c.z,d.z)};
}
// Re-minimize four segment pairs, including endpoint cases. Used only for
// initial discovery. Pressure sweeps still re-minimize after every move.
static inline unsigned closest4(State& s,int i,const int other[4],Pair out[4],bool hit[4],bool current){
    int a[4],b[4];
    for(int k=0;k<4;k++){a[k]=max(i,other[k]);b[k]=min(i,other[k]);}
    const V *x=s.d.x;
    auto read=[&](const int *ix,int j){return gather4(x[ix[0]+j],x[ix[1]+j],x[ix[2]+j],x[ix[3]+j]);};
    auto clamp=[](D z){return _mm256_min_pd(splat(1),_mm256_max_pd(splat(0),z));};
    Four p=read(a,0),q=read(b,0),e=read(a,1)-p,f=read(b,1)-q,r=p-q;
    D ee=_mm256_max_pd(splat(1e-16),e.dot(e)),ff=_mm256_max_pd(splat(1e-16),f.dot(f));
    D ef=e.dot(f),er=e.dot(r),fr=f.dot(r),det=ee*ff-ef*ef;
    D skew=_mm256_cmp_pd(det,splat(1e-19),_CMP_GT_OQ);
    D t=select4(skew,clamp((ef*fr-er*ff)/select4(skew,det,splat(1))),splat(.5));
    D u=(ef*t+fr)/ff;
    D edge=_mm256_or_pd(_mm256_cmp_pd(u,splat(0),_CMP_LT_OQ),_mm256_cmp_pd(u,splat(1),_CMP_GT_OQ));
    u=clamp(u);t=select4(edge,clamp((ef*u-er)/ee),t);
    Four d=r+e*t-f*u;
    D radius=splat(s.rad[i])+_mm256_setr_pd(s.rad[other[0]],s.rad[other[1]],s.rad[other[2]],s.rad[other[3]]);
    D lim=radius+splat(.00098);
    unsigned found=_mm256_movemask_pd(_mm256_cmp_pd(d.dot(d),lim*lim,_CMP_LT_OQ));
    for(unsigned mask=found;mask;mask&=mask-1){
        int k=__builtin_ctz(mask);
        V v=d.lane(k);
        double h=t[k],g=u[k];
        V old=mix(s.prior,a[k],h)-mix(s.prior,b[k],g);
        if(!current && old.dot(v)<0 && old.sq()>.00045*.00045)v=old;
        V normal=v.sq()>1e-22?v*(1./v.length()):V{0.,0.,1.};
        hit[k]=v.sq()<radius[k]*radius[k];
        out[k]={a[k],b[k],h,g,radius[k],1./(2-2*(h*(1-h)+g*(1-g))),normal,old};
    }
    return found;
}

// Four current edge pairs, independently clamped. Full closest-point solve
// after EVERY pressure displacement. No packed approximations to t or u.
static inline void pressure4(State &s,int row,int refine,U* w,std::vector<int>& active){
    Pair *p=s.contact.pair+row;
    const V* x=s.d.x;
    auto get=[&](bool second,int plus){
        auto at=[&](int j){return x[(second?p[j].j:p[j].i)+plus];};
        return gather4(at(0),at(1),at(2),at(3));
    };
    auto clamp=[](D v){return _mm256_min_pd(splat(1),_mm256_max_pd(splat(0),v));};
    Four a=get(false,0),b=get(true,0),e=get(false,1)-a,f=get(true,1)-b,r=a-b;
    D ee=_mm256_max_pd(splat(1e-16),e.dot(e)),ff=_mm256_max_pd(splat(1e-16),f.dot(f));
    D ef=e.dot(f),er=e.dot(r),fr=f.dot(r),det=ee*ff-ef*ef;
    D skew=_mm256_cmp_pd(det,splat(1e-19),_CMP_GT_OQ);
    D t=select4(skew,clamp((ef*fr-er*ff)/select4(skew,det,splat(1))),splat(.5));
    D u=(ef*t+fr)/ff;
    D edge=_mm256_or_pd(_mm256_cmp_pd(u,splat(0),_CMP_LT_OQ),_mm256_cmp_pd(u,splat(1),_CMP_GT_OQ));
    u=clamp(u);t=select4(edge,clamp((ef*u-er)/ee),t);
    Four q=r+e*t-f*u;
    D sq=q.dot(q),gap=_mm256_setr_pd(p[0].gap,p[1].gap,p[2].gap,p[3].gap);
    unsigned hit=_mm256_movemask_pd(_mm256_cmp_pd(sq,gap*gap,_CMP_LT_OQ));
    if(!hit)return;
    Four diff=(a+e*t)-(b+f*u);
    D factor=splat(1)/_mm256_sqrt_pd(_mm256_max_pd(sq,splat(1.e-22)));
    Four normal=q*factor;
    D scale=splat(1)/(splat(2)-splat(2)*(t*(splat(1)-t)+u*(splat(1)-u)));
    for(;hit;hit&=hit-1){
        int j=__builtin_ctz(hit);
        Pair& c=p[j];
        c.t=t[j];c.u=u[j];c.w=scale[j];
        if(sq[j]>1.e-22)c.normal=normal.lane(j);
        double pen=c.gap-diff.lane(j).dot(c.normal)-(refine==2?.20:.025)*c.gap;
        if(pen<=0)continue;
        s.contact.delta[row+j]=c.normal*(min(pen,.00060)*c.w);
        s.tally_pair(c,w);
        active.push_back(row+j);
    }
}
