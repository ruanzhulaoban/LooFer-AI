// One descriptor per operator. Only its index travels in the native instruction.
// The host and workers share this immutable descriptor table in one SystemC process.
#include "systemc.h"
#include "prims/base.h"
#include "utils/prim_utils.h"
#include "utils/memory_utils.h"
#include "utils/config_utils.h"
#include "prims/pd_prims.h"
#include <iostream>
#include "prims/moe_prims.h"
#include <map>

#include "prims/comp_prims.h"
// Compile the original kernels under local names. TensorEvent already performs
// the weight reads (bias-free P1) and handles dynamic QK/AV operands.
template<class Native> struct OperandAdapter : Native {
    template<class... Args> void checkStaticData(Args&&...) {}
    template<class... Args> void checkStaticDataTile(Args&&...) {}
};
struct ProjectionKernel : OperandAdapter<Matmul_f> {
    void initialize() override;
    void taskCore(TaskCoreContext&,string,uint64_t&,uint64_t&,uint64_t&,uint64_t&) override;
};
struct NormKernel : OperandAdapter<rmsnorm_forward> {
    void initialize() override;
    void taskCore(TaskCoreContext&,string,uint64_t&,uint64_t&,uint64_t&,uint64_t&) override;
};
#pragma push_macro("REGISTER_PRIM")
#undef REGISTER_PRIM
#define REGISTER_PRIM(x)
#define Matmul_f ProjectionKernel
#include "matmul_forward.cpp"
#undef Matmul_f
#define rmsnorm_forward NormKernel
#include "rmsnorm_forward.cpp"
#undef rmsnorm_forward
#pragma pop_macro("REGISTER_PRIM")

// Routed execution extensions. No sampling, prefetch or cross-core mutable
// selected_experts state: every shard consumes the same immutable route.
struct RoutedMoE : matmul_forward_moe {
    const json& desc;
    explicit RoutedMoE(const json& op):desc(op){}
    void taskCore(TaskCoreContext& ctx,string,uint64_t& dram,uint64_t& exu,
                  uint64_t& sfu,uint64_t& vec) override {
        std::map<int,int> counts;
        const auto& route=desc.at("routes");
        if(route.size()!=size_t(param_value.at("T")))throw std::invalid_argument("route length");
        for(const auto& row:route){
            std::vector<bool> used(param_value.at("E_N"));
            if(!row.is_array() || row.empty())throw std::invalid_argument("route width");
            for(int id:row){
                if(id<0 || id>=int(used.size()) || used[id])throw std::invalid_argument("expert ID");
                used[id]=true; ++counts[id];
            }
        }
        if(counts.size()!=desc.at("weights").size())throw std::invalid_argument("expert weights");
        int c=param_value.at("C"),o=param_value.at("OC");
        exu=sfu=vec=0;
        for(auto [id,t]:counts){
            ProjectionKernel mm;
            mm.prim_context=prim_context;
            mm.param_value={{"B",1},{"T",t},{"C",c},{"OC",o}};
            mm.initialize();
            uint64_t x=0,y=0,z=0;
            mm.taskCore(ctx,mm.name,dram,x,y,z);
            exu+=x;sfu+=y;vec+=z;
            std::cout<<"EXPERT "<<desc.at("id")<<" "<<ctx.cid<<" "<<id<<" "<<t<<std::endl;
            std::cout<<"KERNEL "<<desc.at("id")<<" "<<ctx.cid<<" Matmul_f "
                     <<t<<" "<<c<<" "<<o<<" 1 "<<x<<" "<<y<<" "<<z<<std::endl;
        }
    }
};

uint64_t loofer_backing(int,const std::string&,int) __attribute__((weak));
class TensorEvent : public NpuBase {
    using U = uint64_t;
    static auto& table() {
        static std::vector<json> entries;
        return entries;
    }
    const json& descriptor() { return table().at(param_value.at("descriptor")); }
public:
    static const json& inputSpec(int index) { return table().at(index); }
    TensorEvent() {
        name="TensorEvent";
        param_name={"descriptor"};
        skip_input=false;
    }
    void parseJson(json op) override {
        op["descriptor"]=int(table().size());
        table().push_back(op);
        NpuBase::parseJson(op);
    }
    void initialize() override {
        // Byte units match the native packetizer even for mixed-width tensors.
        const auto& d=descriptor();
        data_size_input=d.at("operand_bytes").get<std::vector<int>>();
        // Token IDs are external stimulus. A release consumes only a label.
        skip_output=d.at("op")=="tp_free";
        skip_input=skip_output || d.at("op")=="embed" || d.at("op")=="release";
        data_chunk={{"output",descriptor().at("output_bytes").get<int>()}};
    }
    void taskCore(TaskCoreContext& ctx, string, U& dram,U& exu,U& sfu,U& vec) override {
        const auto& d=descriptor();
        exu=0;
        sfu=d.at("sfu").get<U>();
        vec=d.at("vec").get<U>();
        int history=d.at("kv_read"),append=d.at("kv_write");
        auto* loc=prim_context->sram_pos_locator_;
        if(d.contains("anchor")){
            // Move the incoming activation to a stable label before input_label
            // is reused by another receive. No data movement or second allocation.
            auto key=prim_context->datapass_label_->indata[0];
            string anchor=d.at("anchor");
            auto entry=loc->data_map.extract(key);
            if(entry.empty())throw std::runtime_error("missing injection source "+key);
            entry.key()=anchor;
            if(!loc->data_map.insert(std::move(entry)).inserted)
                throw std::runtime_error("duplicate injection anchor "+anchor);
        }
        if(d.contains("move_key")){
            string key=d.at("move_key");
            int size=d.at("move_bytes");
            AddrPosKey entry;
            if(d.at("op")=="kv_recv"){
                if(loc->findPair(key,entry)>=0)throw std::runtime_error("KV destination occupied");
                sram_write_append_generic(ctx,size,dram,key,true,loc,0);
            }else{
                if(loc->findPair(key,entry)<0 || entry.size-entry.left_byte!=size)throw std::runtime_error("KV source missing");
                loc->deletePair(key);
                if(loc->findPair(key,entry)>=0)throw std::runtime_error("KV source still live");
            }
            std::cout<<"KVMOVE "<<d.at("id")<<" "<<ctx.cid<<" "<<key<<" "<<size<<std::endl;
        }
        U useful=0;
        if(d.value("partial_add",false)){
            Merge_matmul merge;
            merge.prim_context=prim_context;
            merge.param_value={{"B",1},{"T",1},{"C",d.at("output_bytes").get<int>()/2},{"dim",1},{"slice",2}};
            merge.taskCore(ctx,merge.name,dram,exu,sfu,vec);
        } else if(d.contains("routes")){
            RoutedMoE moe(d);
            auto shape=d.at("kernels").at(0);
            int t=d.at("tokens"),c=shape.at(1),o=shape.at(2);
            moe.prim_context=prim_context;
            moe.param_value={{"B",1},{"T",t},{"C",c},{"OC",o},{"E_N",d.at("expert_count").get<int>()}};
            moe.taskCore(ctx,moe.name,dram,exu,sfu,vec);
            for(const auto& row:d.at("routes")) useful+=U(row.size())*c*o;
        } else if(d.contains("native")){
            rope_forward rope;
            swiglu_forward gate;
            Residual_f residual;
            attention_forward_pd attention;
            const auto& spec=d.at("native");
            string kind=spec.at("kind");
            NpuBase* op=nullptr;
            if(kind=="rope_forward")op=&rope;
            else if(kind=="swiglu_forward")op=&gate;
            else if(kind=="Residual_f")op=&residual;
            else if(kind=="Attention_f_pd")op=&attention;
            else throw std::runtime_error("unknown native primitive");
            op->prim_context=prim_context;
            op->param_value=spec.at("params").get<std::unordered_map<string,int>>();
            op->data_byte=2;
            op->initialize();
            string label=kind;
            if(op==&rope){
                U addr=spec.at("table");
                op->data_chunk_addr["sincos"]=addr;
                label+=std::to_string(addr)+"_"+std::to_string(op->param_value.at("T"));
            }
            if(op==&attention){
                const int slot=d.at("kv_slot");
                const int stride=d.value("kv_stride",1);
                const int unit=d.at("read_bytes").get<int>()/d.at("tokens").get<int>()-2*attention.param_value.at("C");
                const int block=d.value("kv_block",0);
                const int width=block ? block*unit : std::max(unit,history+append);
                if(unit<=0 || history%unit || append%unit || width<=0)
                    throw std::runtime_error("invalid KV layout");
                auto keyFor=[&](int b,int v){
                    return string(ETERNAL_PREFIX KVCACHE_PREFIX)+(v?"v#":"k#")+std::to_string(slot*stride+b);
                };
                auto restore=[&](string& key,AddrPosKey& entry,int spill){
                    if(!spill)return;
                    sram_first_write_generic(ctx,spill-entry.left_byte,entry.dram_addr,dram,nullptr,key,true,loc);
                    if(loc->findPair(key,entry)!=0)throw std::runtime_error("KV restore failed");
                };
                auto saved=std::move(prim_context->batch_info_);
                attention.inp_offset=1024;
                int restored=0, scores=0, pairs=attention.param_value.at("B");
                exu=sfu=vec=0;
                for(int offset=0;offset<history || offset==0;offset+=width){
                    int b=offset/width, bytes=std::min(width,history-offset);
                    prim_context->batch_info_.clear();
                    if(bytes){
                        for(int v=0;v<2;++v){
                            auto key=keyFor(b,v);
                            AddrPosKey entry;
                            int flag=loc->findPair(key,entry);
                            if(flag<0 || entry.size-entry.left_byte!=bytes/2)throw std::runtime_error("missing KV block "+key);
                            restored+=flag ? flag-entry.left_byte : 0;
                            if(block){
                                // Consume K before fetching V. Their residency need not overlap.
                                restore(key,entry,flag);
                                sram_read_generic(ctx,bytes/2,0,dram,entry.alloc_id,true,loc);
                            }
                        }
                        if(!block)prim_context->batch_info_.emplace_back(slot*stride+b,DECODE,d.at("tokens").get<int>());
                    }
                    int lanes=bytes/unit*d.at("tokens").get<int>();
                    if(!offset)lanes+=pairs-history/unit*d.at("tokens").get<int>();
                    attention.param_value["B"]=lanes;
                    attention.initialize();
                    for(auto key:{"preatt","att"})
                        attention.data_chunk_addr[key]=GetFromPairedVector(attention.data_chunk,key);
                    U x=0,y=0,z=0;
                    attention.taskCore(ctx,label,dram,x,y,z);
                    exu+=x;sfu+=y;vec+=z;scores+=attention.data_chunk_addr.at("att");
                    if(bytes){
                        for(int v=0;v<2;++v){
                            auto key=keyFor(b,v);
                            AddrPosKey entry;
                            if(!block && loc->findPair(key,entry)!=0)throw std::runtime_error("KV block exceeds SRAM: "+key);
                        }
                        std::cout<<"KVB "<<d.at("id")<<" "<<slot<<" "<<b<<" "<<bytes<<std::endl;
                    }
                }
                prim_context->batch_info_=std::move(saved);
                useful=exu/2;
                for(int off=history;off<history+append;){
                    int take=std::min(width-off%width,history+append-off);
                    for(int v=0;v<2;++v){
                        auto key=keyFor(off/width,v);
                        AddrPosKey entry;
                        int flag=loc->findPair(key,entry);
                        if(off%width && flag>0){
                            restore(key,entry,flag);
                            std::cout<<"KVTAIL "<<d.at("id")<<" "<<slot<<" "<<flag-entry.left_byte<<std::endl;
                            flag=0;
                        }
                        if(off%width ? flag!=0 || entry.size-entry.left_byte!=off%width/2 : flag>=0)
                            throw std::runtime_error("invalid KV append "+key);
                        auto before=sc_time_stamp();
                        loc->updateKVPair(ctx,key,0,take/2);
                        dram+=(sc_time_stamp()-before).to_seconds()*1e9;
                        if(loc->findPair(key,entry)<0 || entry.size-entry.left_byte!=(off%width+take)/2)
                            throw std::runtime_error("PD append mismatch: "+key);
                    }
                    off+=take;
                }
                if(d.value("kv_final",false)){
                    int released=0;
                    for(int off=0;off<history+append;off+=width){
                        for(int v=0;v<2;++v){
                            auto key=keyFor(off/width,v);
                            AddrPosKey entry;
                            if(loc->findPair(key,entry)<0)throw std::runtime_error("missing final KV "+key);
                            released+=entry.size-entry.left_byte;
                            loc->deletePair(key);
                            if(loc->findPair(key,entry)>=0)throw std::runtime_error("live KV after release");
                        }
                    }
                    std::cout<<"KVFREE "<<d.at("id")<<" "<<slot<<" "<<released<<std::endl;
                }
                std::cout<<"PDKV "<<d.at("id")<<" "<<slot<<" "<<history<<" "<<append<<" "
                         <<restored<<" "<<scores<<std::endl;
            }else op->taskCore(ctx,label,dram,exu,sfu,vec);
            std::cout<<"NATIVE "<<d.at("id")<<" "<<ctx.cid<<" "<<kind<<" "<<exu<<" "<<sfu<<" "<<vec<<std::endl;
        } else if(d.contains("kernels")){
            for(const auto& shape:d.at("kernels")){
                int t=shape.at(0),c=shape.at(1),o=shape.at(2),copies=shape.at(3);
                ProjectionKernel mm;
                NormKernel norm;
                NpuBase& kernel=o ? static_cast<NpuBase&>(mm) : static_cast<NpuBase&>(norm);
                kernel.prim_context=prim_context;
                kernel.param_value={{"B",1},{"T",t},{"C",c},{"OC",o},{"N",t}};
                kernel.initialize();
                U x=0,y=0,z=0;
                kernel.taskCore(ctx,kernel.name,dram,x,y,z);
                exu+=copies*x; sfu+=copies*y; vec+=copies*z;
                useful+=U(t)*c*o*copies;
                std::cout<<"KERNEL "<<d.at("id")<<" "<<ctx.cid<<" "<<kernel.name<<" "
                         <<t<<" "<<c<<" "<<o<<" "<<copies<<" "<<x<<" "<<y<<" "<<z<<std::endl;
            }
        } else if(d.at("mac")!=0) throw std::runtime_error("missing native kernel");
        if(d.at("op")=="embed")sram_read_generic_temp(ctx,d.at("read_bytes").get<int>(),0,dram);
        U tile=d.at("tile_bytes"),loaded=0,hit=0;
        if(!tile || tile>HW_SRAM_SIZE)throw std::runtime_error("invalid native tile");
        for(const auto& region:d.at("weights")){
            U addr=region.at(0),remaining=region.at(1);
            while(remaining){
                int length=std::min(tile,remaining);
                // SramPosLocator::addPair skips writeback only for _w/_b suffixes.
                // Keep both range coordinates so differently sized tiles cannot alias.
                string key=ETERNAL_PREFIX "w_"+std::to_string(addr)+"_"+std::to_string(length)+"_w";
                AddrPosKey entry;
                int spill=loc->findPair(key,entry);
                int fetch=spill<0 ? length : std::min(length,spill);
                checkStaticData(ctx,dram,addr,length,key,false);
                loaded+=fetch;hit+=length-fetch;
                if(!d.at("retain").get<bool>())loc->deletePair(key);
                addr+=length;remaining-=length;
            }
        }
        auto* manager=ctx.sram_manager_;
        U occupied=0,slack=0;
        for(const auto& pair:loc->data_map){
            const auto& entry=pair.second;
            if(!entry.valid || !entry.size)continue;
            if(!entry.alloc_id || manager->get_allocation_byte_capacity(entry.alloc_id)!=entry.size)
                throw std::runtime_error("SRAM allocation mismatch "+pair.first);
            occupied+=entry.size;
            slack+=entry.left_byte;
        }
        if(occupied!=U(manager->get_used_blocks_count())*manager->block_size_ || occupied>HW_SRAM_SIZE)
            throw std::runtime_error("SRAM block accounting mismatch");
        std::cout<<"SRAMSTAT "<<d.at("id")<<" "<<ctx.cid<<" "<<manager->block_size_<<" "<<occupied<<" "<<slack<<std::endl;
        std::cout<<"EVENT "<<d.at("id")<<" "<<ctx.cid<<" "<<exu<<" "<<sfu<<" "<<vec
                 <<" "<<loaded<<" "<<hit<<" "<<history<<" "<<append<<" "<<useful<<std::endl;
    }
};
REGISTER_PRIM(TensorEvent)
const json& loofer_input(int index) { return TensorEvent::inputSpec(index); }

// Native byte-addressed SRAM and cast, two bytes per partial sum.
#include "prims/comp_prims.h"
class MergePartial : public Merge_matmul {
public:
    MergePartial(){ name="MergePartial"; }
    void initialize() override {
        Merge_matmul::initialize();
        // One native multi-source receive backs all equal-size partials.
        // Pack adjacent aligned reads into the available label slots.
        const int n=param_value.at("slice");
        if(n<=MAX_SPLIT_NUM)return;
        const int bytes=data_size_input.at(0);
        if(n>255 || bytes%64 || bytes>INT32_MAX/n)
            throw std::invalid_argument("invalid packed partials");
        data_size_input.resize(MAX_SPLIT_NUM);
        for(int i=0;i<MAX_SPLIT_NUM;++i)
            data_size_input[i]=bytes*(n/MAX_SPLIT_NUM+(i<n%MAX_SPLIT_NUM));
    }
    void taskCore(TaskCoreContext& ctx,string label,uint64_t& dram,uint64_t& exu,
                  uint64_t& sfu,uint64_t& vec) override {
        Merge_matmul::taskCore(ctx,label,dram,exu,sfu,vec);
        exu=exu/2*(param_value.at("slice")-1);
        std::cout<<"REDUCE "<<ctx.cid<<" "<<exu<<std::endl;
    }
};
REGISTER_PRIM(MergePartial)
