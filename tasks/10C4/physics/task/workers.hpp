// The calling thread takes a lane. All others sleep between substeps.
// Each job only touches its own strands, and reductions happen on return.
#include <condition_variable>
#include <functional>
#include <mutex>
#include <thread>
template<int Width> struct Team {
 static constexpr int size=Width;
 std::thread worker[size-1];
 std::mutex m;
 std::condition_variable next,done;
 std::function<void(int)> work;
 unsigned epoch=0;
 int pending=0;
 bool quit=false;
 Team(){
   for(int j=1;j<size;j++)worker[j-1]=std::thread([this,j]{
     std::unique_lock<std::mutex> lk(m);
     unsigned seen=0;
     while(true){
       next.wait(lk,[&]{return quit||epoch!=seen;});
       if(quit)return;
       seen=epoch;lk.unlock();work(j);lk.lock();
       if(!--pending)done.notify_one();
     }
   });
 }
 ~Team(){
   {std::lock_guard<std::mutex> lk(m);quit=true;}
   next.notify_all();
   for(auto &t:worker)t.join();
 }
 template<class F> void run(F job){
   std::unique_lock<std::mutex> lk(m);
   pending=size-1;work=job;++epoch;
   lk.unlock();next.notify_all();job(0);lk.lock();
   done.wait(lk,[this]{return !pending;});
 }
};

using Lanes=Team<4>;
