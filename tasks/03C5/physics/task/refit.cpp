// Included from layout.cpp. Always evaluate the new geometry first.
// The screen-space optical LOD is never an input to the solvers.
namespace {
struct Test {
    const Point *base,*live;
    const double *centre,*radius,*next_centre,*next_radius,*origin;
    int n;
};
struct Refit {
    const Point *v,*pigment;
    const Coating *grain;
    const int *ids;
    Point *out,*rgb;
    int n,stride;
};

}
// Bound projected displacement from the actual lens and distance.
// d is a Euclidean motion bound in metres. For a ball around a grain
// use its closest possible depth and its furthest lateral coordinate.
// Guard against both float32 world-space and projection roundoff.
extern "C" float drift(const double* camera,const Test* t,int count) {
    Lens lens(camera);
    float worst=0.f;
    #pragma omp parallel for num_threads(6) schedule(dynamic,1) reduction(max:worst)
    for(int k=0;k<count;++k){
        const Test& s=t[k];
        float local=0;
        for(int i=0;i<s.n;++i){
            if(s.base){
                Point p=s.base[i],q=s.live[i];
                if(p.x==q.x && p.y==q.y && p.z==q.z)continue;
                Point a=lens.project(p),b=lens.project(q);
                if(!(min(a.z,b.z)>.006f && abs(a.z-b.z)<.000010f)){local=1;break;}
                local=max(local,2*max(abs(a.x-b.x),abs(a.y-b.y)));
            }else{
                auto c=s.centre+3*i,r=s.radius+3*i,u=s.next_centre+3*i,v=s.next_radius+3*i;
                if((r[0]>0)!=(v[0]>0)){local=1;break;}
                if(r[0]<=0)continue;
                Point a=lens.project({float(c[0]+s.origin[0]),float(c[1]+s.origin[1]),float(c[2]+s.origin[2])});
                double travel=0,resize=0;
                for(int j=0;j<3;++j){
                    travel+=(u[j]-c[j])*(u[j]-c[j]);
                    resize=max(resize,abs(v[j]-r[j]));
                }
                // Same 2.4 relief bound as the sphere rejection test.
                float d=float(sqrt(travel)+2.4*resize)+.0000006f;
                float R=float(2.4*max({r[0],r[1],r[2]}));
                float z=a.z-R-d;
                if(!(z>.006f && d<.000010f)){local=1;break;}
                float lateral=(max(abs(a.x-W*.5f),abs(a.y-H*.5f))*a.z+R*lens.f)/z;
                local=max(local,2*d*(lens.f+lateral)/z+.0005f);
            }
        }
        worst=max(worst,local);
    }
    return worst;
}
extern "C" void refit(const Refit* tasks,int count){
    #pragma omp parallel for num_threads(6) schedule(dynamic,1)
    for(int k=0;k<count;++k){
        auto& s=tasks[k];
        if(s.grain){
            for(int i=0;i<s.n;++i){
                int a=s.ids[i];
                s.grain->publish(a/s.stride,a,i);
            }
        }else for(int i=0;i<s.n;++i){
            int a=s.ids[i];
            s.out[i]=s.v[a];s.rgb[i]=s.pigment[a];
        }
    }
}
// Bubbles move several millimetres and never act as blockers. Evaluate
// each live bubble separately against the guarded half-resolution bins.
extern "C" void moving_surface(const double *camera,Job *job,GrainLayer* g){
    Lens lens(camera);
    auto& p=g->moving;
    p.prepare(*job,lens,nullptr);
    p.screen(0,job->m,nullptr);
    p.hide(0,job->m,g->depth.data());
    p.trim(nullptr);
}

// Compare against the original visible vertices, not the previous frame.
// All packed coordinates must also move by less than a micrometre in 3-D.
extern "C" int stationary(const float *a,const float *b,int n){
    for(int i=0;i<n*3;i+=3){
        float x=a[i]-b[i],y=a[i+1]-b[i+1],z=a[i+2]-b[i+2];
        if(!(x*x+y*y+z*z<1.e-12f))return 0;
    }
    return 1;
}
