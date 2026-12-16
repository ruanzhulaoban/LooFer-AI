// One descriptor per operator. Only its index travels in the native instruction.
// The host and workers share this immutable descriptor table in one SystemC process.
#include "systemc.h"
#include "prims/base.h"
#include "utils/prim_utils.h"
#include "utils/memory_utils.h"
#include "utils/config_utils.h"
#include <map>
#include <iostream>

class TensorEvent : public NpuBase {
    using U = uint64_t;
    static auto& table() {
        static std::vector<json> entries;
        return entries;
    }
    const json& descriptor() { return table().at(param_value.at("descriptor")); }
    struct Store {
        U cursor=0;
        std::map<U,std::pair<U,U>> blocks;
    };
public:
    TensorEvent() {
        name="TensorEvent";
        param_name={"descriptor"};
        // Operand reads are specified in bytes, including local skip connections.
        skip_input=true;
    }
    void parseJson(json op) override {
        op["descriptor"]=int(table().size());
        table().push_back(op);
        NpuBase::parseJson(op);
    }
    void initialize() override {
        // Byte units match the native packetizer even for mixed-width tensors.
        // Supply the previous label to NpuBase for lifetime management.
        // taskCore accounts for the read once, so skip_input remains true.
        data_size_input={descriptor().at("read_bytes").get<int>()};
        data_chunk={{"output",descriptor().at("output_bytes").get<int>()}};
    }
    void taskCore(TaskCoreContext& ctx, string, U& dram,U& exu,U& sfu,U& vec) override {
        const auto& d=descriptor();
        exu=d.at("mac").get<U>()*2;
        sfu=d.at("sfu").get<U>();
        vec=d.at("vec").get<U>();
        int reads=d.at("read_bytes").get<int>();
        if(reads) sram_read_generic_temp(ctx,reads,0,dram);
        static std::map<int,Store> memory;
        auto& cache=memory[ctx.cid];
        U lo=d.at("weight_start"), hi=HW_SRAM_SIZE, tile=d.at("tile_bytes");
        U loaded=0,hit=0;
        if(!tile || lo>=hi || tile>hi-lo)throw std::runtime_error("INVALID_WEIGHT_REGION");
        for(const auto& region:d.at("weights")){
            U addr=region.at(0), remaining=region.at(1);
            while(remaining){
                U length=std::min(tile,remaining),local;
                auto found=cache.blocks.find(addr);
                if(found!=cache.blocks.end() && found->second.second==length){
                    local=found->second.first; hit+=length;
                }else{
                    if(cache.cursor<lo || cache.cursor+length>hi)cache.cursor=lo;
                    local=cache.cursor;
                    for(auto it=cache.blocks.begin();it!=cache.blocks.end();){
                        auto [base,size]=it->second;
                        if(base<local+length && local<base+size)it=cache.blocks.erase(it);
                        else ++it;
                    }
                    if(d.at("retain").get<bool>())cache.blocks[addr]={local,length};
                    int saved=*ctx.sram_addr;
                    *ctx.sram_addr=local/8;
                    sram_first_write_generic(ctx,length,addr,dram,nullptr);
                    *ctx.sram_addr=saved;
                    cache.cursor+=length; loaded+=length;
                }
                sram_read_generic(ctx,length,local/8,dram);
                addr+=length;remaining-=length;
            }
        }
        int pos=d.at("kv_address").get<int>()/8;
        int history=d.at("kv_read"),append=d.at("kv_write");
        if(history)sram_read_generic(ctx,history,pos,dram);
        if(append){
            int saved=*ctx.sram_addr;
            *ctx.sram_addr=pos+history/8;
            sram_write_append_generic(ctx,append,dram);
            *ctx.sram_addr=saved;
        }
        std::cout<<"EVENT "<<d.at("id")<<" "<<ctx.cid<<" "<<exu<<" "<<sfu<<" "<<vec
                 <<" "<<loaded<<" "<<hit<<" "<<history<<" "<<append<<std::endl;
    }
};
REGISTER_PRIM(TensorEvent)
