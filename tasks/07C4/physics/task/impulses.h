// Four disjoint constraints per packet. The next slot of each body strictly
// increases in encounter order. Each sweep therefore sees exactly the same
// predecessors as scalar projected Gauss-Seidel, even for a fixed body.
using Vec=__m256d;
struct Triple { Vec x,y,z; };
inline Triple operator+(Triple a, Triple b){return {a.x+b.x,a.y+b.y,a.z+b.z};}
inline Triple operator-(Triple a, Triple b){return {a.x-b.x,a.y-b.y,a.z-b.z};}
inline Triple operator*(Triple a, Vec b){return {a.x*b,a.y*b,a.z*b};}
inline Triple operator/(Triple a, Vec b){return {a.x/b,a.y/b,a.z/b};}
inline Vec dot3(Triple a,Triple b){return a.x*b.x+a.y*b.y+a.z*b.z;}
inline Triple cross3(Triple a,Triple b){
    return {a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x};
}
inline Triple choose(Vec mask,Triple a,Triple b){
    return {_mm256_blendv_pd(b.x,a.x,mask),_mm256_blendv_pd(b.y,a.y,mask),_mm256_blendv_pd(b.z,a.z,mask)};
}
inline void transpose(Vec& a,Vec& b,Vec& c,Vec& d){
    Vec x=_mm256_unpacklo_pd(a,b), y=_mm256_unpackhi_pd(a,b);
    Vec z=_mm256_unpacklo_pd(c,d), w=_mm256_unpackhi_pd(c,d);
    a=_mm256_permute2f128_pd(x,z,0x20); b=_mm256_permute2f128_pd(y,w,0x20);
    c=_mm256_permute2f128_pd(x,z,0x31); d=_mm256_permute2f128_pd(y,w,0x31);
}
struct alignas(64) Speed {Vec v,w;};
struct State4 {
    Triple v,w;
    Vec inv,ii;
    void gather(Speed* s,const int* id){
        v={s[id[0]].v,s[id[1]].v,s[id[2]].v};inv=s[id[3]].v;
        w={s[id[0]].w,s[id[1]].w,s[id[2]].w};ii=s[id[3]].w;
        transpose(v.x,v.y,v.z,inv);transpose(w.x,w.y,w.z,ii);
    }
    void scatter(Speed* s,const int* id){
        transpose(v.x,v.y,v.z,inv);transpose(w.x,w.y,w.z,ii);
        s[id[0]]={v.x,w.x};s[id[1]]={v.y,w.y};s[id[2]]={v.z,w.z};s[id[3]]={inv,ii};
    }
};
struct alignas(64) Packet {
    int i[4],j[4],used;
    Triple arm,leg,n,u,c;
    Vec den,d,bias,imp,mu,closing;
    // Empty lanes and the wall side of a contact use private zero-inertia
    // slots. They never read or write a real particle.
    void clear(int dummy){
        used=0;
        for(int l=0;l<4;l++){i[l]=dummy+l;j[l]=dummy+4+l;}
        arm=leg=n=u=c=Triple{};
        bias=imp=mu=_mm256_setzero_pd();
    }
    static void store(Triple& a,int l,const V& v){a.x[l]=v[0];a.y[l]=v[1];a.z[l]=v[2];}
    static V load(const Triple& a,int l){return V(a.x[l],a.y[l],a.z[l]);}
    // All rows use pre-projection speeds for impact sound and work.
    // Match the double-precision Eigen dot order (x+y)+z, without FMA.
    void prepare(Speed* s){
        State4 a,b;
        a.gather(s,i);b.gather(s,j);
        Triple ax=cross3(arm,n),bx=cross3(leg,n);
        den=(a.inv+a.ii*dot3(ax,ax))+(b.inv+b.ii*dot3(bx,bx));
        d=(a.inv+a.ii*dot3(arm,arm))+(b.inv+b.ii*dot3(leg,leg));
        Triple rel=a.v+cross3(a.w,arm)-u-(b.v+cross3(b.w,leg));
        Vec zero=_mm256_setzero_pd();
        closing=_mm256_max_pd(zero-dot3(rel,n),zero);
        for(int l=used;l<4;l++)den[l]=d[l]=1.;
    }
    // Apply the previous estimate through this step's Jacobian. Project
    // can retract it completely, including both angular contributions.
    void warm(Speed* s){
        State4 a,b;
        a.gather(s,i);b.gather(s,j);
        Triple push=n*imp+c;
        a.v=a.v+push*a.inv;a.w=a.w+cross3(arm,push)*a.ii;
        b.v=b.v-push*b.inv;b.w=b.w-cross3(leg,push)*b.ii;
        a.scatter(s,i);b.scatter(s,j);
    }
    void project(Speed* s){
        State4 a,b;
        a.gather(s,i);b.gather(s,j);
        Triple vel=a.v+cross3(a.w,arm)-u-(b.v+cross3(b.w,leg));
        Vec vn=dot3(vel,n),zero=_mm256_setzero_pd();
        Vec active=_mm256_or_pd(_mm256_cmp_pd(imp,zero,_CMP_NEQ_OQ),
                                _mm256_cmp_pd(bias+vn,zero,_CMP_LT_OQ));
        if(!_mm256_movemask_pd(active))return;
        Vec delta=_mm256_max_pd((zero-(bias+vn))/den,zero-imp);
        imp+=delta;
        Triple trial=c-(vel-n*vn)/d;
        Vec mag=dot3(trial,trial),bound=imp*mu;
        Vec clamp_mask=_mm256_cmp_pd(mag,bound*bound,_CMP_GT_OQ);
        // Inactive lanes keep c below, so they cannot require friction
        // normalization. Do not invoke sqrt/div solely for a discarded lane.
        if(_mm256_movemask_pd(_mm256_and_pd(clamp_mask,active))){
            Vec safe=_mm256_blendv_pd(_mm256_set1_pd(1.),mag,clamp_mask);
            trial=choose(clamp_mask,trial*(bound/_mm256_sqrt_pd(safe)),trial);
        }
        Triple next=choose(active,trial,c);
        Triple push=n*delta+next-c;
        c=next;
        a.v=a.v+push*a.inv;a.w=a.w+cross3(arm,push)*a.ii;
        b.v=b.v-push*b.inv;b.w=b.w-cross3(leg,push)*b.ii;
        a.scatter(s,i);b.scatter(s,j);
    }
};
