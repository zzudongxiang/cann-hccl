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
    // 检查链路资源是否准备就绪
    for (auto& opCommTransport : algResResp_->opTransportResponse) {
        u32 planeId = 0;
        for (auto& transport : opCommTransport) {
            for (u32 i = 0; i < transport.links.size(); i++) {
                if (transport.status[i] == TransportStatus::READY) {
                    HCCL_INFO(                                                                              //
                        "[zzudongxiang]userRank[%u], linkType[%d], planeId[%d], linkIndex[%d]",             //
                        transport.links[i]->GetRemoteRank(), transport.links[i]->GetLinkType(), planeId, i  //
                    );
                }
            }
            planeId++;
        }
    }
    // TODO: 实现对AlignedReduceScatterDoubleRingv2::RunAsync的调用
    HCCL_DEBUG("[CollAlignedReduceScatterDoubleRingv2For91093Executor][KernelRun]zzudongxiang");
    return HCCL_SUCCESS;
}

HcclResult CollAlignedReduceScatterDoubleRingv2For91093Executor::CalcCommInfo(  //
    std::vector<LevelNSubCommTransport>& opTransport                            //
) {
    TransportMemType inputType = TransportMemType::RESERVED;
    TransportMemType outputType = TransportMemType::RESERVED;
    CHK_RET(CalcTransportMemType(inputType, outputType));
    CHK_RET(CalcLevel0CommInfo(inputType, outputType, opTransport));
    CHK_RET(CalcLevel1CommInfo(inputType, outputType, opTransport));
    CHK_RET(CalcLevel2CommInfo(inputType, outputType, opTransport));
    return HCCL_SUCCESS;
}

HcclResult CollAlignedReduceScatterDoubleRingv2For91093Executor::CalcTransportMemType(  //
    TransportMemType& inputType,                                                        //
    TransportMemType& outputType                                                        //
) {
    if (workflowMode_ == HcclWorkflowMode::HCCL_WORKFLOW_MODE_OP_BASE) {
        inputType = TransportMemType::CCL_INPUT;
        outputType = scratchMemFlag_ ? TransportMemType::SCRATCH : TransportMemType::CCL_OUTPUT;
    } else {
        inputType = TransportMemType::PARAM_INPUT;
        outputType = scratchMemFlag_ ? TransportMemType::SCRATCH : TransportMemType::PARAM_OUTPUT;
    }
    HCCL_INFO(                                                                          //
        "[CollAlignedReduceScatterDoubleRingv2For91093Executor][CalcTransportMemType]"  //
        "tag[%s] inputType[%d], outputType[%d]",                                        //
        tag_.c_str(), inputType, outputType                                             //
    );
    return HCCL_SUCCESS;
}

HcclResult CollAlignedReduceScatterDoubleRingv2For91093Executor::CalcLevel0CommInfo(  //
    TransportMemType inputType,                                                       //
    TransportMemType outputType,                                                      //
    std::vector<LevelNSubCommTransport>& opTransport                                  //
) {
    CommParaInfo commParaLevel0(COMM_LEVEL0, CommType::COMM_TAG_DOUBLE_RING_V2);
    CHK_RET(CalcCommPlaneInfo(tag_, commParaLevel0, opTransport[COMM_LEVEL0], inputType, outputType));
    return HCCL_SUCCESS;
}

HcclResult CollAlignedReduceScatterDoubleRingv2For91093Executor::CalcLevel2CommInfo(  //
    TransportMemType inputType,                                                       //
    TransportMemType outputType,                                                      //
    std::vector<LevelNSubCommTransport>& opTransport                                  //
) {
    CommParaInfo commParaLevel2(COMM_LEVEL2, CommType::COMM_TAG_RING_INNER);
    CHK_RET(CalcCommPlaneInfo(tag_, commParaLevel2, opTransport[COMM_LEVEL2], inputType, outputType));
    return HCCL_SUCCESS;
}

REGISTER_EXEC(                                            //
    "AlignedReduceScatterDoubleRingv2For91093Executor",   //
    AlignedReduceScatterDoubleRingv2For91093,             //
    CollAlignedReduceScatterDoubleRingv2For91093Executor  //
);

}  // namespace hccl
