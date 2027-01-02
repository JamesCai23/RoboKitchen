// 10P. Conservative local AABB traversal for the original world-space
// vertical rays. Leaves retain the authored mesh and barycentric convention.
#include <vector>
#include <numeric>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
struct Vec{ double v[3]; };
struct Face{ Vec pt[3]; };
struct Node {
    double lo[3],hi[3];
    int first,last,left,right;
};
struct Tree {
    std::vector<Node> nodes;
    std::vector<Face> f;
    Tree(const Face* data,int n):f(data,data+n){nodes.reserve(n/3);build(0,n);}
    int build(int a,int b){
        Node cur{{1e9,1e9,1e9},{-1e9,-1e9,-1e9},a,b,-1,-1};
        for(int k=a;k<b;++k)for(auto& p:f[k].pt)for(int j=0;j<3;++j){
            cur.lo[j]=std::min(cur.lo[j],p.v[j]);
            cur.hi[j]=std::max(cur.hi[j],p.v[j]);
        }
        int id=nodes.size();
        nodes.push_back(cur);
        if(b-a>8){
            int ax=0;
            for(int i=1;i<3;++i)if(cur.hi[i]-cur.lo[i]>cur.hi[ax]-cur.lo[ax])ax=i;
            int middle=(a+b)/2;
            auto centroid=[ax](const Face& t){return t.pt[0].v[ax]+t.pt[1].v[ax]+t.pt[2].v[ax];};
            std::nth_element(f.begin()+a,f.begin()+middle,f.begin()+b,[&](const Face& x,const Face& y){return centroid(x)<centroid(y);});
            int l=build(a,middle),r=build(middle,b);
            nodes[id].left=l;nodes[id].right=r;
        }
        return id;
    }
    void visit(int i,const double* local,const double* inc,const double* R,const double* o,
               double x,double y,double maxz,double& top) const {
        auto& node=nodes[i];
        double near=top-o[2]-1.e-9,far=maxz-o[2]+1.e-9;
        for(int j=0;j<3;++j){
            double a=node.lo[j]-1.e-8-local[j],b=node.hi[j]+1.e-8-local[j];
            if(std::abs(inc[j])<1.e-14){
                if(a>0.||b<0.)return;
            }else{
                a/=inc[j];b/=inc[j];
                if(a>b)std::swap(a,b);
                near=std::max(near,a);far=std::min(far,b);
                if(near>far)return;
            }
        }
        if(node.left>=0){
            visit(node.left,local,inc,R,o,x,y,maxz,top);
            visit(node.right,local,inc,R,o,x,y,maxz,top);
            return;
        }
        for(int k=node.first;k<node.last;++k){
            double p[3][3];
            for(int u=0;u<3;++u){
                auto pt=f[k].pt[u].v;
                for(int v=0;v<3;++v)p[u][v]=R[3*v]*pt[0]+R[3*v+1]*pt[1]+R[3*v+2]*pt[2];
            }
            double dx=x-p[0][0],dy=y-p[0][1];
            double bx=p[1][0]-p[0][0],by=p[1][1]-p[0][1],bz=p[1][2]-p[0][2];
            double cx=p[2][0]-p[0][0],cy=p[2][1]-p[0][1],cz=p[2][2]-p[0][2];
            double det=bx*cy-by*cx;
            if(std::abs(det)<1.e-20)continue;
            double u=(dx*cy-dy*cx)/det,v=(bx*dy-by*dx)/det;
            double z=o[2]+p[0][2]+u*bz+v*cz;
            if(u>=-1.e-8 && v>=-1.e-8 && u+v<=1.+1.e-8 && z<=maxz && z>top)top=z;
        }
    }
};
extern "C" Tree* build(const Face* faces,int n){return new Tree(faces,n);}
extern "C" void free_tree(Tree* tree){delete tree;}
extern "C" void intersect(const Tree* tree,int id,const double* o,const double* R,const double* xy,
        double* top,int64_t* owner,int n,double maxz){
    for(int i=0;i<n;++i){
        double x=xy[2*i]-o[0],y=xy[2*i+1]-o[1],local[3];
        for(int j=0;j<3;++j)local[j]=R[j]*x+R[3+j]*y;
        double old=top[i];
        tree->visit(0,local,R+6,R,o,x,y,maxz,top[i]);
        if(top[i]>old)owner[i]=id;
    }
}

extern "C" void temperature(void** p,int count,int limit,double fx){
    const auto ids=(const uint32_t*)p[0];
    const auto z=(const float*)p[1];
    const auto labels=(const int32_t*)p[2];
    const auto tissue=(const bool*)p[3];
    const auto room=(const uint16_t*)p[4];
    const auto temp=(const double*)p[5],box=(const double*)p[6],bounds=(const double*)p[7];
    const auto eye=(const double*)p[8],axes=(const double*)p[9],pos=(const double*)p[10],rot=(const double*)p[11];
    auto ck=(uint16_t*)p[12];
    for(int i=0;i<count;++i){
        ck[i]=0;
        if(ids[i]>=uint32_t(limit) || !(z[i]>0.) || !std::isfinite(z[i]))continue;
        int key=ids[i],j=labels[key];
        if(j<0){ck[i]=room[key];continue;}
        if(j>=30){ck[i]=uint16_t(std::nearbyint((box[j-30]+273.15)*100));continue;}
        double x=(4.*(i%288)+2.5-576)/fx,y=(324-4.*(i/288)-2.5)/fx;
        double local[3]={};
        for(int d=0;d<3;++d){
            double ray=x*axes[d]+y*axes[d+3]+axes[d+6];
            double rel=eye[d]-pos[3*j+d]+ray*z[i];
            for(int k=0;k<3;++k)local[k]+=rel*rot[9*j+3*d+k];
        }
        const double* lo=bounds+6*j;
        const double* hi=lo+3;
        bool good=true;
        for(int k=0;k<3;++k)if(local[k]<lo[k]-.004||local[k]>hi[k]+.004)good=false;
        if(!good)continue;
        double q=std::min(1.,std::max(0.,(local[2]-lo[2])/(hi[2]-lo[2])));
        const double* field=temp+4*j;
        double value=field[tissue[key]?2:0];
        value+=(field[3]-value)*std::max(0.,1.-4*q);
        value+=(field[1]-value)*.16*(1.-q);
        ck[i]=uint16_t(std::nearbyint((value+273.15)*100));
    }
}

// The contact disk and its additional optical rim share the same trees.
// Test candidate bodies and cast all rays through one foreign call.
extern "C" void trace_batch(const Tree* const* trees,const double* radii,int count,
    const double* p,const double* rotations,const int64_t* body,const double* tip,
    const double* xy,int n,double radius,double* top,int64_t* owner){
    for(int i=0;i<count;++i){
        const double *o=p+3*i;
        double dx=o[0]-tip[0],dy=o[1]-tip[1];
        if(std::sqrt(dx*dx+dy*dy)<=radii[i]+radius)
            intersect(trees[i],i,o,rotations+9*body[i],xy,top,owner,n,tip[2]);
    }
}
