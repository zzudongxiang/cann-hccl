#include "aligned_reduce_scatter_double_ring_v2.h"
#include "alg_template_register.h"

namespace hccl {
AlignedReduceScatterDoubleRingv2::AlignedReduceScatterDoubleRingv2(HcclDispatcher const dispatcher)
    : AlgTemplateBase(dispatcher) {}

AlignedReduceScatterDoubleRingv2::~AlignedReduceScatterDoubleRingv2() {}

HcclResult AlignedReduceScatterDoubleRingv2::RunAsync(  //
    u32 const rank,                                     //
    u32 const rankSize,                                 //
    std::vector<LINK> const &links                      //
) {
    // TODO: 实现算法的逻辑编排
    HCCL_INFO("[AlignedReduceScatterDoubleRingv2][RunAsync]zzudongxiang");
    return HCCL_SUCCESS;
}

HcclResult AlignedReduceScatterDoubleRingv2::Prepare(  //
    DeviceMem &inputMem,                               //
    DeviceMem &outputMem,                              //
    u64 const count,                                   //
    HcclDataType const dataType,                       //
    Stream const &stream                               //
) {
    // TODO: Do Prepare
    return HCCL_SUCCESS;
}

REGISTER_TEMPLATE(TemplateType::TEMPLATE_REDUCESCATTER_DB_RING_V2, AlignedReduceScatterDoubleRingv2);

}  // namespace hccl
