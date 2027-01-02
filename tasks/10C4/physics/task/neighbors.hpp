// Keep the predictor's eight buckets in their original order. Append nodes
// only after each strand, since a strand never collides with itself. Entries
// are packed in insertion order and read backwards, exactly like the old
// linked lists. Preserve even accidental hash aliases.
struct Neighbors {
 struct Row { unsigned short keys[8]; };
 struct Bin { unsigned short offset,size; };
 vector<Row> rows;
 vector<Bin> bins;
 vector<unsigned short> members,occupied;
 template<class Sep,class Test>
 void visit(V* x,double step,const vector<int>& strands,Sep diameter,Test test){
   rows.resize(strands.size()*N);
   members.resize(rows.size());
   bins.resize(H);
   occupied.clear();
   unsigned slot=0;
   for(int k:strands)for(int i=k*N;i<k*N+N;i++){
     V p=x[i]*step;
     int a=floor(p.x),b=floor(p.y),c=floor(p.z);
     int da=p.x-a>.5?1:-1,db=p.y-b>.5?1:-1,dc=p.z-c>.5?1:-1;
     auto* h=rows[slot++].keys;
     h[0]=key(a,b,c);h[1]=key(a,b,c+dc);
     h[2]=key(a,b+db,c);h[3]=key(a,b+db,c+dc);
     h[4]=key(a+da,b,c);h[5]=key(a+da,b,c+dc);
     h[6]=key(a+da,b+db,c);h[7]=key(a+da,b+db,c+dc);
     if(!bins[h[0]].size++)occupied.push_back(h[0]);
   }
   unsigned end=0;
   for(int id:occupied){auto& b=bins[id];b.offset=end;end+=b.size;b.size=0;}
   slot=0;
   for(int k:strands){
     const double sep=diameter(k);
     for(int i=k*N;i<k*N+N;i++){
       auto& row=rows[slot++];
       V point=x[i];
       for(auto id:row.keys){
         Bin b=bins[id];
         for(int m=b.offset+b.size-1;m>=b.offset;--m)test(i,members[m],point,sep);
       }
       x[i]=point;
     }
     for(int j=0;j<N;j++){
        auto& b=bins[rows[slot-N+j].keys[0]];
        members[b.offset+b.size++]=k*N+j;
     }
   }
   for(int id:occupied)bins[id].size=0;
 }
};
