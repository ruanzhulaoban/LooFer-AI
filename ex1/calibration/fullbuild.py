"""Link an extra registered NpuBase primitive. Do not rewrite upstream sources."""
from pathlib import Path
import sys,os,shlex,json,subprocess
root=Path(__file__).resolve().parent
sim=Path(os.environ.get("WAFER_SIM",root.parents[2]/"wafer-sim/upstream")).resolve()
build=sim/"build"
rows=json.loads((build/"compile_commands.json").read_text())
row=next(r for r in rows if r["file"].endswith("/base/npu_base.cpp"))
flags=['-DUSE_SRAM_MANAGER=1']
cmd=shlex.split(row["command"])
cmd[1:1]=flags
cmd[cmd.index("-o")+1]="tensor_event.o"
cmd[-1:]=["-I",str(sim/"llm/src/prims/comp_prims"),"-x","c++",str(root/"exec14.h"),"-O1"]
subprocess.run(cmd,cwd=build,check=True)
link=shlex.split((build/"CMakeFiles/npusim.dir/link.txt").read_text())
link[link.index("-o")+1]="npusim-loofer"
link.insert(link.index("-o"),"tensor_event.o")
def custom(unit,changes):
    src=sim/'llm/src'/unit
    body=src.read_text()
    for old,new in changes:
        if body.count(old)!=1:raise RuntimeError(f"upstream changed: {unit} {old}")
        body=body.replace(old,new)
    target=build/('loofer_'+src.name)
    obj=str(target)+'.manager.o'
    command=shlex.split(next(r['command'] for r in rows if r['file']==str(src)))
    command[1:1]=flags
    i=command.index('-o')+1
    link[link.index(command[i])]=obj
    command[i]=obj
    command[-1:]=[str(target),'-O1']
    if unit=='utils/memory_utils.cpp':
        body=body.replace('sram_manager_->get_address_index(alloc_id)', 'sram_manager_->get_address(alloc_id)*8/sram_bitw')
    if not target.exists() or target.read_text()!=body:target.write_text(body)
    if not Path(obj).exists() or target.stat().st_mtime>Path(obj).stat().st_mtime:
        subprocess.run(command,cwd=build,check=True)
# Relink every upstream unit with conditional allocation logic, including
# the worker which instantiates the conditional inline SRAM writer.
for unit in rows:
    path=Path(unit['file'])
    if not path.is_relative_to(sim/'llm/src'):continue
    if path.name in ('memory.cpp','memory_utils.cpp','npu_base.cpp','attention_forward_pd.cpp'):continue
    if 'USE_SRAM_MANAGER' not in path.read_text() and path.name!='workercore.cpp':continue
    cc=shlex.split(unit['command'])
    idx=cc.index('-o')+1
    if cc[idx] not in link:continue
    obj=build/(cc[idx]+'.manager.o')
    link[link.index(cc[idx])]=str(obj)
    cc[idx]=str(obj)
    if not obj.exists() or path.stat().st_mtime>obj.stat().st_mtime:
        subprocess.run(cc[:1]+flags+cc[1:]+['-O1'],cwd=build,check=True)
# Preserve native checkInputData, including the per-label restore and SRAM read.
# A view has its own byte range, distinct from the backing allocation size.
custom('prims/base/npu_base.cpp',[
    ('<< name << " of Core " << cid','<< name << " of Core " << context.cid'),
    ('void NpuBase::parseAddress',"""const json& loofer_input(int);
uint64_t loofer_backing(int,const std::string&,int) __attribute__((weak));
void NpuBase::parseAddress"""),
    ('            if (flag == -1) {\n                LOG_ERROR(npu_base.cpp)',"""            if (name=="TensorEvent") {
                auto& label=prim_context->datapass_label_->indata[p];
                const auto& d=loofer_input(param_value.at("descriptor"));
                if(flag<0)throw std::runtime_error("missing activation "+label+" for "+d.at("op").get<string>());
                int capacity=data_size_input[p];
                if(capacity>HW_SRAM_SIZE || (inp_key.size-inp_key.left_byte!=capacity && !(label==INPUT_LABEL && !inp_key.size)))
                    throw std::runtime_error("activation size mismatch "+label+" for "+d.at("op").get<string>()+
                        " expected "+std::to_string(capacity)+" got "+std::to_string(inp_key.size));
                std::cout<<"ACT "<<d.at("id")<<" "<<context.cid<<" "<<p<<" "<<label<<" "
                         <<capacity<<" "<<d.at("input_reads").at(p)<<" "<<(flag>0?flag-inp_key.left_byte:0)<<std::endl;
            }
            if (flag == -1) {
                LOG_ERROR(npu_base.cpp)"""),
    ('context, flag, inp_global_addr, dram_time, dram_start,',
     'context, flag-inp_key.left_byte, inp_key.dram_addr, dram_time, dram_start,'),
    ('sram_first_write_generic(context, flag, label_global_addr, dram_time,\n                                 dram_start, label_name, true,',
     'sram_first_write_generic(context, data_byte * data_size_label, label_global_addr, dram_time,\n                                 dram_start, label_name, true,'),
    ('        sram_read_generic(context, data_byte * data_size_input[p],\n                          inp_sram_offset, dram_time, input_key.alloc_id, true,\n                          prim_context->sram_pos_locator_);',"""        if(name=="TensorEvent"){
            const auto& d=loofer_input(param_value.at("descriptor"));
            int width=GetCoreHWConfig(context.cid)->sram_bitwidth/8;
            int total=0;
            for(const auto& span:d.at("input_spans").at(p)){
                int start=span[0], bytes=span[1];
                if(start<0 || bytes<=0 || start>data_size_input[p]-bytes)
                    throw std::runtime_error("invalid activation span");
                sram_read_generic(context,bytes+start%width,0,dram_time,input_key.alloc_id,true,prim_context->sram_pos_locator_,start);
                total+=bytes;
            }
            if(total!=d.at("input_reads").at(p))throw std::runtime_error("activation read size");
        }else sram_read_generic(context, data_byte * data_size_input[p],
                          inp_sram_offset, dram_time,input_key.alloc_id,true,prim_context->sram_pos_locator_);""")])
# Positive weights retain the upstream divisor semantics. Negative values
# encode exact bytes for a packed, variable-length EP destination.
custom('monitor/config_helper_core.cpp',[
    ('CalculatePacketNum(output_size, work.cast[index].weight,',"""
                    int slice = work.cast[index].weight;
                    if (slice < 0) {
                        if (-slice > output_size || prim->datatype)
                            throw std::invalid_argument("invalid EP slice");
                        std::cout<<"EP_SEND "<<work.cast[index].dest<<" "<<-slice<<std::endl;
                    }
                    CalculatePacketNum(slice < 0 ? -slice : output_size, slice < 0 ? 1 : slice,""")])
if '--dramsys' in sys.argv:
    # Build private translation units, leaving the wafer-sim checkout untouched.
    link[link.index("npusim-loofer")]="npusim-loofer-dram"
    custom('memory/dramsys_wrapper.cpp',[('    return recordable ?',r"""
    // All worker initiators bind to one DRAMSys multi-target socket.
    static std::shared_ptr<::DRAMSys::DRAMSys> shared;
    if (!std::getenv("LOOFER_PRIVATE_DRAM")) {
        if (!shared) shared=std::make_shared<::DRAMSys::DRAMSys>("SharedDRAMSys",config);
        return shared;
    }
    return recordable ?""")])
# Stable, disjoint backing ranges. Freed SRAM does not free the backing store.
alloc=r"""
#include <map>
#include <cstdlib>
uint64_t loofer_backing(int core,const std::string& key,int bytes){
if(SPEC_USE_BEHA_DRAM)return 1024;
static uint64_t next=std::stoull(std::getenv("LOOFER_SPILL_BASE"));
static std::map<std::pair<int,std::string>,std::pair<uint64_t,uint64_t>> table;
auto& slot=table[{core,key}];
if(!bytes && !slot.second)throw std::runtime_error("missing spill backing");
if(uint64_t(bytes)>slot.second){
    uint64_t length=(uint64_t(bytes)+2047)/2048*2048;
    slot={next,length}; next+=length;
}
return slot.first;
}
"""
custom('common/memory.cpp',[('#include <iostream>','#include <iostream>'+alloc),
    ('sram_spill_back_generic(context, spill_size,\n                                data_map[min_label].dram_addr, dram_time);',"""
        auto& victim=data_map[min_label];
        victim.alloc_id=0;
        auto tail=min_label.substr(min_label.size()-2);
        if(tail!="_w" && tail!="_b"){
            int bytes=spill_size-victim.left_byte;
            victim.dram_addr=loofer_backing(cid,min_label,bytes);
            sram_spill_back_generic(context,bytes,victim.dram_addr,dram_time);
        }"""),
    ('if (result.left_byte > data_size_in_byte)', 'if (result.left_byte >= data_size_in_byte)'),
    ('result.left_byte -= data_size_in_byte;', 'result.left_byte -= data_size_in_byte; addPair(key,result,false);'),
    ('while (tmp * alignment_byte < data_size_in_byte)', 'while (tmp * alignment_byte < data_size_in_byte-result.left_byte)'),
    ('u_int64_t dram_time_tmp;', 'u_int64_t dram_time_tmp=0;')])
custom('prims/pd_prims/attention_forward_pd.cpp',[
    (f'context, flag, {v}cache.dram_addr',f'context, flag-{v}cache.left_byte, {v}cache.dram_addr')
    for v in 'kv']+[
    (f'sram_read_generic(context, {v}cache.size, sram_offset,',
     f'prim_context->sram_pos_locator_->findPair(label_decode_{v}, {v}cache);\n        sram_read_generic(context, {v}cache.size-{v}cache.left_byte, sram_offset,')
    for v in 'kv'])
dma=r"""
if(!SPEC_USE_BEHA_DRAM && !dummy_alloc && data_size_in_byte>0){
    constexpr uint64_t burst=DRAM_BURST_BYTE;
    uint64_t base=global_addr/burst*burst;
    uint64_t count=(global_addr-base+data_size_in_byte+burst-1)/burst;
    if(base+count*burst>std::stoull(std::getenv("LOOFER_DRAM_SIZE")))
        throw std::runtime_error("DRAM address outside configured capacity");
    auto start=sc_time_stamp();
    context.nb_dcache->reconfigure(base,count,1,burst*8,WRITE_FLAG);
    wait(*context.e_nbdram);
    auto elapsed=sc_time_stamp()-start;
    std::cout<<"DMA "<<context.cid<<" "<<WRITE_FLAG<<" "<<base<<" "<<count*burst
             <<" "<<start.value()<<" "<<sc_time_stamp().value()<<std::endl;
    auto cycles=(uint64_t(data_size_in_byte)*8+sram_bitw*SRAM_BANKS-1)/(sram_bitw*SRAM_BANKS);
    sc_time local(cycles*(WRITE_FLAG ? RAM_READ_LATENCY : RAM_WRITE_LATENCY),SC_NS);
    if(local>elapsed)wait(local-elapsed);
    return;
}
"""
marker='int sram_bitw = GetCoreHWConfig(context.cid)->sram_bitwidth;'
custom('utils/memory_utils.cpp',[
    # Keep residual spill traffic in the selected DRAM model.
    ("""        nb_dcache->reconfigure(inp_global_addr +
                                   cache_lines * cache_count * dma_read_count,
                               1, cache_count, cache_lines, 0);
        start_nbdram = sc_time_stamp();

        context.event_engine->add_event("Core " + ToHexString(context.cid),
                                        "W_Dram", "B",
                                        Trace_event_util("W_Dram"));
        wait(*e_nbdram);
        context.event_engine->add_event("Core " + ToHexString(context.cid),
                                        "W_Dram", "E",
                                        Trace_event_util("W_Dram"));
""","""        if (!SPEC_USE_BEHA_DRAM)
            nb_dcache->reconfigure(inp_global_addr +
                                   cache_lines * cache_count * dma_read_count,
                               1, cache_count, cache_lines, 0);
        start_nbdram = sc_time_stamp();

        context.event_engine->add_event("Core " + ToHexString(context.cid),
                                        "W_Dram", "B",
                                        Trace_event_util("W_Dram"));
        if (SPEC_USE_BEHA_DRAM) {
            // Match the read tail: one complete transfer at behavioral bandwidth.
            auto require_byte = cache_count * cache_lines / 8;
            float need_NS = (float)require_byte / HW_BEHA_DRAM_UTIL /
                            (15.0 * GetCoreHWConfig(context.cid)->dram_bw / 8);
            wait(static_cast<int>(need_NS), SC_NS);
        } else {
            wait(*e_nbdram);
        }
        context.event_engine->add_event("Core " + ToHexString(context.cid),
                                        "W_Dram", "E",
                                        Trace_event_util("W_Dram"));
"""),
    ('<< sram_addr_temp;\n            << std::endl;', '<< sram_addr_temp;'),
    ('sram_addr_offset = sram_manager_->get_address_index(alloc_id);',
     'sram_addr_offset = sram_manager_->get_address(alloc_id)*8/sram_bitw;'),
    ('    if (dummy_alloc == false) {','    if (dummy_alloc == false) {'+dma.replace('WRITE_FLAG','0')),
    ('u_int64_t global_addr, u_int64_t &dram_time) {\n    '+marker,
     'u_int64_t global_addr, u_int64_t &dram_time) {\n    '+marker+dma.replace('WRITE_FLAG','1').replace('!dummy_alloc','true'))])
subprocess.run(link,cwd=build,check=True)
