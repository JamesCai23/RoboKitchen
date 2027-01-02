// Fixed linearization lives for one substep only. Four independent rows,
// with exactly the same binary64 interpolation order as State::propose.
// Recompute the displacement, slip, Coulomb caps and relaxation every sweep.
struct alignas(64) Fixed4 {
    int i[4],j[4];
    D t,u,gap;
    Four normal,old;
    D w;
    U tally[4][4];
    void prepare(const Pair* p) {
        for(int k=0;k<4;k++){
            const auto& a=p[k];
            i[k]=a.i;j[k]=a.j;
            t[k]=a.t;u[k]=a.u;gap[k]=a.gap;w[k]=a.w;
            normal.x[k]=a.normal.x;normal.y[k]=a.normal.y;normal.z[k]=a.normal.z;
            old.x[k]=a.previous.x;old.y[k]=a.previous.y;old.z[k]=a.previous.z;
            auto q=[](double z){return U(_mm_cvtsd_si64(_mm_set_sd(z*0x1p44)));};
            tally[k][0]=q(1-a.t);tally[k][1]=q(a.t);
            tally[k][2]=q(1-a.u);tally[k][3]=q(a.u);
        }
    }
    inline void project(State& s,int row,U* weight,std::vector<int>& active) const {
        const V *x=s.d.x;
        auto gather=[&](const int *id,int step){
            return gather4(x[id[0]+step],x[id[1]+step],x[id[2]+step],x[id[3]+step]);
        };
        Four a=gather(i,0),b=gather(j,0);
        Four delta=(a+(gather(i,1)-a)*t)-(b+(gather(j,1)-b)*u);
        D pen=gap-delta.dot(normal);
        D live=_mm256_cmp_pd(pen,splat(0),_CMP_GT_OQ);
        unsigned bits=_mm256_movemask_pd(live);
        if(!bits)return;
        Four slip=delta-old;
        Four tangent=slip-normal*slip.dot(normal);
        D dish=_mm256_cmp_pd(a.x,splat(s.d.boundary[6]+.135),_CMP_LT_OQ);
        Four dp=normal*pen-tangent.cap(select4(dish,splat(.46),splat(.32))*pen,live);
        dp=dp.cap(splat(.0006),_mm256_and_pd(live,dish))*(select4(dish,splat(.86),splat(.89))*w);
        for(;bits;bits&=bits-1){
            int k=__builtin_ctz(bits);
            s.contact.delta[row+k]=dp.lane(k);
            weight[i[k]]+=tally[k][0];weight[i[k]+1]+=tally[k][1];
            weight[j[k]]+=tally[k][2];weight[j[k]+1]+=tally[k][3];
            active.push_back(row+k);
        }
    }
};
