#include "coll_aligned_reduce_scatter_double_ring_v2_for_910_93_executor.h"
#include "alg_template_register.h"

namespace hccl {
CollAlignedReduceScatterDoubleRingv2For91093Executor::CollAlignedReduceScatterDoubleRingv2For91093Executor(  //
    HcclDispatcher const dispatcher,                                                                         //
    std::unique_ptr<TopoMatcher>& topoMatcher                                                                //
    )
    : CollReduceScatterRingFor91093Executor(dispatcher, topoMatcher) {
    DMAReduceFlag_ = (workflowMode_ == HcclWorkflowMode::HCCL_WORKFLOW_MODE_OP_BASE);
    HCCL_DEBUG(                                                         //
        "[CollAlignedReduceScatterDoubleRingv2For91093Executor][init]"  //
        "DMAReduceFlag[%u]",                                            //
        DMAReduceFlag_                                                  //
    );
}
HcclResult CollAlignedReduceScatterDoubleRingv2For91093Executor::KernelRun(OpParam const& param, ExecMem& execMem) {
    // TODO: 实现对AlignedReduceScatterDoubleRingv2::RunAsync的调用
    HCCL_DEBUG("[CollAlignedReduceScatterDoubleRingv2For91093Executor][KernelRun]zzudongxiang");
    return HCCL_SUCCESS;
}

REGISTER_EXEC(                                            //
    "AlignedReduceScatterDoubleRingv2For91093Executor",   //
    AlignedReduceScatterDoubleRingv2For91093,             //
    CollAlignedReduceScatterDoubleRingv2For91093Executor  //
);

}  // namespace hccl
