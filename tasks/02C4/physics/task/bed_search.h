// Ordered impulse application, parallel geometry. A contact within 0.18 mm
// of a segment must have its midpoint inside reach + food radius + .18 mm.
// Sort by x bucket once and reject blocks of 16 by conservative y/z slabs.
// The short keys never participate in the distance, tie break, or response.
#include <immintrin.h>
extern "C" void plate_grid(int count,const V*plates,V*xyz,V*x,double*u,double*radius,
        double*fm,double*mass,V*v,V*temp,V*delta,double*slip,double dt){
    constexpr int bins=512;
    struct Hit {I id; V normal; double gap,t;};
    struct Row {Hit hits[16]; I well; int n;};
    struct Work {
        V mid[N],sorted[N];
        int id[N],index[N],key[N],start[bins+1];
        short y[N+16],z[N+16];
        std::vector<Row> rows;
    };
    static thread_local Work work;
    auto &w=work;
    bool possible=false;
    for(int h=0;h<count && !possible;h++)
        for(int j=0;j<2;j++)
            if(xyz[h].z<1.065 && fabs(xyz[h].x-plates[j].x)<.108000001 &&
               fabs(xyz[h].y-plates[j].y)<.108000001)possible=true;
    if(!possible)return;
    auto bucket=[](double x){return int(std::clamp(x*800.+688.,0.,511.));};
    auto key=[](double x){return short(std::clamp(x*24576.,-32768.,32767.));};
    std::fill_n(w.start,bins+1,0);
    double reach=0.;int rows=0;
    for(int i=0;i<N;i++){
        if(i%K==K-1 || x[i].x>=plates[0].x+.135 || x[i].z>=1.08)continue;
        V m=(x[i]+x[i+1])*.5;
        int b=bucket(m.x);
        ++w.start[b];w.key[rows]=b;w.mid[rows]=m;w.index[rows++]=i;
        reach=max(reach,(x[i+1]-x[i]).length()*.5+.0009*(1+.28*u[i]));
    }
    if(!rows)return;
    for(int b=1;b<=bins;b++)w.start[b]+=w.start[b-1];
    for(int j=0;j<rows;j++){
        int k=--w.start[w.key[j]];
        V p=w.mid[j]; w.id[k]=w.index[j];w.sorted[k]=p;
        w.y[k]=key(p.y);w.z[k]=key(p.z);
    }
    w.rows.resize(count);
    // No mutable mass, thermal, or velocity reads until all rows are ready.
    auto *out=w.rows.data();
    #pragma omp parallel for num_threads(3) if(rows>2600) schedule(static,8)
    for(int h=0;h<count;h++){
        auto &result=out[h];result.n=0;
        V p=xyz[h]; if(p.z>=1.065)continue;
        auto dr=[&](int j){V q=p-plates[j];return sqrt(q.x*q.x+q.y*q.y);};
        double d0=dr(0),d1=dr(1);
        if(min(d0,d1)>=.108)continue;
        result.well=d1<d0;
        double r=reach+radius[h]+.000180001;
        double pad=r+1.e-10,cut=r*r,d2[16];
        int order[16],n=0;
        const int end=w.start[bucket(p.x+pad)+1];
        auto yl=_mm256_set1_epi16(key(p.y-pad)),yh=_mm256_set1_epi16(key(p.y+pad));
        auto zl=_mm256_set1_epi16(key(p.z-pad)),zh=_mm256_set1_epi16(key(p.z+pad));
        for(int base=w.start[bucket(p.x-pad)];base<end;base+=16){
            auto y=_mm256_loadu_si256((const __m256i*)(w.y+base));
            auto z=_mm256_loadu_si256((const __m256i*)(w.z+base));
            auto reject=_mm256_cmpgt_epi16(yl,y)|_mm256_cmpgt_epi16(y,yh)|
                        _mm256_cmpgt_epi16(zl,z)|_mm256_cmpgt_epi16(z,zh);
            unsigned matches=~unsigned(_mm256_movemask_epi8(reject))&0x55555555u;
            for(;matches;matches&=matches-1){
                int k=base+__builtin_ctz(matches)/2;
                if(k>=end)break;
                double ds=(p-w.sorted[k]).sq();
                if(ds>cut)continue;
                int i=w.id[k],pos=n;
                while(pos && (ds<d2[pos-1] || (ds==d2[pos-1] && i<order[pos-1]))){
                    if(pos<16){order[pos]=order[pos-1];d2[pos]=d2[pos-1];}
                    --pos;
                }
                if(pos<16){order[pos]=i;d2[pos]=ds;}
                if(n<16)++n;
                if(n==16)cut=d2[15];
            }
        }
        for(int j=0;j<n;j++){
            int i=order[j];
            V d=p-x[i],e=x[i+1]-x[i];
            double t=unit(d.dot(e)/max(1.e-12,e.sq()));
            d-=e*t;double dist=d.length(),gap=dist-radius[h]-.0009*(1+.28*u[i]);
            if(gap>=.00018)continue;
            double norm=max(dist,1.e-8);
            result.hits[result.n++]={i,{d.x/norm,d.y/norm,d.z/norm},gap,t};
        }
    }
    for(I h=0;h<count;h++){
        Row &row=out[h];
        for(int j=0;j<row.n;j++){
            auto &a=row.hits[j];
            bed(1,&h,&a.id,&row.well,&a.t,&a.normal,&a.gap,fm,mass,v,temp,delta,slip,dt);
        }
    }
}

// One in-flight plate solve on the control thread's last fetched state.
// No Kit, USD, tensor view, or Python object enters the worker. The
// existing ordered bed solver owns v and slip until the same-step join.
#include <mutex>
#include <thread>
#include <condition_variable>
#include <exception>
struct BedJob {
    int n;
    const V*plates;
    V *xyz,*x;
    double *u,*radius,*fm,*mass;
    V *v,*temp,*delta;
    double *slip,dt;
    void run() const {
        plate_grid(n,plates,xyz,x,u,radius,fm,mass,v,temp,delta,slip,dt);
    }
};
class PlateWorker {
    std::mutex mutex;
    std::condition_variable changed;
    bool running=false, stop=false, failed=false;
    BedJob job{};
    std::thread worker;
    void loop(){
        std::unique_lock<std::mutex> lock(mutex);
        for(;;){
            changed.wait(lock,[&]{return running||stop;});
            if(stop)return;
            lock.unlock();
            bool error=false;
            try {job.run();} catch(...) {error=true;}
            lock.lock();
            failed=error; running=false;
            changed.notify_one();
        }
    }
public:
    PlateWorker(): worker(&PlateWorker::loop,this){}
    int begin(BedJob inputs){
        std::lock_guard<std::mutex> lock(mutex);
        if(running)return -1;
        job=inputs; running=true;
        changed.notify_one();
        return 0;
    }
    int join(){
        std::unique_lock<std::mutex> lock(mutex);
        changed.wait(lock,[&]{return !running;});
        return failed?-1:0;
    }
    ~PlateWorker(){
        join();
        {std::lock_guard<std::mutex> lock(mutex);stop=true;}
        changed.notify_one();
        worker.join();
    }
};
static PlateWorker& plate_worker(){
    static thread_local PlateWorker team;
    return team;
}
extern "C" int begin_bed(int n,const V*plates,V*xyz,V*x,double*u,double*radius,
        double*fm,double*mass,V*v,V*temp,V*delta,double*slip,double dt){
    return plate_worker().begin({n,plates,xyz,x,u,radius,fm,mass,v,temp,delta,slip,dt});
}
extern "C" int finish_bed(){return plate_worker().join();}
